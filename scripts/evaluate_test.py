"""Bước 6: chấm M1-M5 trên Test NYC, một lần duy nhất. Ghi results/test_*.csv.

    python scripts/evaluate_test.py --dry-run   # thử đường chạy với M1 trên Validation, không đọc nhãn Test, không ghi file
    python scripts/evaluate_test.py             # chạy thật; đã chạy rồi thì từ chối train lại
    python scripts/evaluate_test.py --reuse     # chỉ lập lại bảng từ điểm đã lưu trong outputs/

Cấu hình chốt trước khi mở nhãn Test: train chỉ trên Train (như bước 5, để ngưỡng Validation còn dùng được), tham số
mặc định, LR và LightGBM, mô hình chính là LightGBM M2. Ngưỡng F1 lấy từ điểm Validation của bước 5, không dò lại.
"""
import _bootstrap  # noqa: F401

import argparse
import time

import numpy as np
import pandas as pd
from compare_models import ALGORITHMS, BRANCH, LADDER, OUT, SCORES as VAL_SCORES, USER, branch_of

from src.data.config import PROJECT_ROOT
from src.data.dataset import INTERIM, load_features, load_labels
from src.eval.baseline import predict_baseline, train_baseline
from src.eval.metrics import bootstrap_compare, compute_all_metrics, find_best_threshold

SCORES = PROJECT_ROOT / "outputs" / "test_scores_models.parquet"
K = [500, 1000, 5000]


def show(df: pd.DataFrame, name: str, write: bool) -> None:
    if write:
        df.to_csv(OUT / f"test_{name}.csv", index=False, encoding="utf-8", float_format="%.4f")
    print(f"\n== {name}\n{df.round(4).to_string(index=False)}", flush=True)


def predict(split: str, models: list[str], dataset: str = "yelpnyc") -> pd.DataFrame:
    """Train trên Train NYC, trả về điểm của tập `split` thuộc `dataset`. Chỉ đọc nhãn Train NYC.

    Điểm Validation NYC phải trùng với bước 5, nếu không thì dừng trước khi mở nhãn của tập cần chấm.
    """
    x, y = load_features(splits=("train", "val")), load_labels(splits=("train",))
    part = {s: x[x["split"] == s] for s in ("train", "val")}
    del x
    target = load_features(dataset, splits=(split,))
    if list(target.columns) != list(part["train"].columns):
        raise ValueError(f"cột đặc trưng của {dataset} khác bộ đã train")
    if not (part["train"]["review_id"].array == y["review_id"].array).all():
        raise ValueError("đặc trưng và nhãn lệch thứ tự review")
    old = pd.read_parquet(VAL_SCORES).set_index("review_id").loc[part["val"]["review_id"]]
    out = target[["review_id"]].reset_index(drop=True)
    for short, kind in ALGORITHMS.items():
        for m in models:
            start = time.time()
            use = [c for c in part["train"].columns[2:] if branch_of(c) in LADDER[m][0]]
            use.sort(key=lambda c: list(BRANCH).index(branch_of(c)))
            model = train_baseline(part["train"][use], y["label"].astype(int).to_numpy(), kind)
            gap = np.abs(predict_baseline(model, part["val"][use]) - old[f"{short} {m}"].to_numpy()).max()
            if gap > 1e-6:
                raise ValueError(f"{short} {m} khác mô hình bước 5 (lệch {gap:.2g}), chưa mở nhãn")
            out[f"{short} {m}"] = predict_baseline(model, target[use])
            print(f"{short} {m}: {time.time() - start:.0f} giây, trùng bước 5", flush=True)
    return out


def report(s: pd.DataFrame, split: str, models: list[str], write: bool) -> None:
    root = INTERIM / "yelpnyc"
    val = pd.read_parquet(VAL_SCORES).merge(load_labels(splits=("val",)), on="review_id", validate="1:1")
    d = load_labels(splits=(split,), final_test=split == "test")
    d = d.merge(pd.read_parquet(root / "reviews.parquet", columns=["review_id", "user_id"]), on="review_id")
    d = d.merge(pd.read_parquet(root / "feat_behavior.parquet", columns=["review_id", "beh_n_reviews"]), on="review_id")
    n = len(d)
    d = d.merge(s, on="review_id", validate="1:1")
    if not len(d) == n == len(s):
        raise ValueError(f"điểm không khớp tập {split}")
    y, yv = d["label"].astype(int).to_numpy(), val["label"].astype(int).to_numpy()

    tables, points, rows = [], [], []
    for short in ALGORITHMS:
        score = {m: d[f"{short} {m}"].to_numpy(float) for m in models}
        t = bootstrap_compare(y, score, groups=d["user_id"], baseline={m: LADDER[m][1] for m in models})
        t.insert(0, "algorithm", short)
        t.insert(2, "features", ["+".join(LADDER[m][0]) for m in t["model"]])
        t["ap_val"] = [compute_all_metrics(yv, val[f"{short} {m}"], k_values=[])["average_precision"] for m in t["model"]]
        t["filter_rate"], t["filter_rate_val"] = y.mean(), yv.mean()
        tables.append(t)
        for m in models:
            cut = find_best_threshold(yv, val[f"{short} {m}"])[0]
            r = compute_all_metrics(y, score[m], k_values=K, threshold=cut)
            points.append({"algorithm": short, "model": m, "threshold_from_val": cut, "flagged": (score[m] >= cut).mean()}
                          | {k: r[k] for k in ("f1_binary", "precision_binary", "recall_binary")}
                          | {k: v for k, v in r.items() if "@" in k})
    show(pd.concat(tables), "comparison", write)
    show(pd.DataFrame(points), "operating_point", write)
    for name, g in d.groupby(pd.cut(d["beh_n_reviews"], USER[0], labels=USER[1]), observed=True).groups.items():
        for m in models:
            r = compute_all_metrics(y[g], d.loc[g, f"LightGBM {m}"], k_values=[])
            rows.append({"user": name, "n_reviews": len(g), "filter_rate": y[g].mean(), "model": m,
                         "ap": r["average_precision"], "auc": r["auc_roc"]})
    show(pd.DataFrame(rows), "segments", write)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        return report(predict("val", ["M1"]), "val", ["M1"], write=False)
    if not a.reuse:
        if SCORES.exists():
            raise SystemExit(f"{SCORES} đã có: Test chỉ chạy một lần. Dùng --reuse để lập lại bảng.")
        predict("test", list(LADDER)).to_parquet(SCORES, index=False)
    report(pd.read_parquet(SCORES), "test", list(LADDER), write=True)


if __name__ == "__main__":
    main()
