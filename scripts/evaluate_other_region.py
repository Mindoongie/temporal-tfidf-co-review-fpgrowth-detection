"""Bước 6, phần kiểm tra thêm: chấm mô hình đã chốt trên vùng ngoài NYC, một lần. Ghi results/other_region_*.csv.

Chạy trước (đặc trưng tính trong vùng, bộ biến đổi fit trên Train NYC):
    python scripts/make_split.py --other
    python scripts/make_features.py <behavior|text|patterns|anomaly> --dataset yelpzip_other
    python scripts/make_graph_features.py --dataset yelpzip_other

    python scripts/evaluate_other_region.py --dry-run   # thử với M1 trên Validation NYC, không đọc nhãn vùng khác
    python scripts/evaluate_other_region.py             # chạy thật; đã chạy rồi thì từ chối
    python scripts/evaluate_other_region.py --reuse     # chỉ lập lại bảng từ điểm đã lưu

Chốt trước khi mở nhãn: mô hình và ngưỡng như Test NYC. Kết quả chính là toàn bộ vùng. Hai lát cắt kèm theo: cùng thời kỳ
với Test NYC (tách ảnh hưởng của thời gian), và user không có mặt ở NYC.
"""
import _bootstrap  # noqa: F401

import argparse

import pandas as pd
from compare_models import ALGORITHMS, LADDER, OUT, SCORES as VAL_SCORES, USER
from evaluate_test import predict

from src.data.config import PROJECT_ROOT
from src.data.dataset import INTERIM, load_labels
from src.eval.metrics import bootstrap_compare, compute_all_metrics, find_best_threshold

SCORES = PROJECT_ROOT / "outputs" / "other_region_scores_models.parquet"
K = [500, 1000, 5000]
TEST_START = pd.Timestamp("2014-07-21")         # ngày đầu của Test NYC, docs/data.md


def show(df: pd.DataFrame, name: str, write: bool) -> None:
    if write:
        df.to_csv(OUT / f"other_region_{name}.csv", index=False, encoding="utf-8", float_format="%.4f")
    print(f"\n== {name}\n{df.round(4).to_string(index=False)}", flush=True)


def report(s: pd.DataFrame, dataset: str, split: str, models: list[str], write: bool) -> None:
    root = INTERIM / dataset
    val = pd.read_parquet(VAL_SCORES).merge(load_labels(splits=("val",)), on="review_id", validate="1:1")
    yv = val["label"].astype(int).to_numpy()
    d = load_labels(dataset, splits=(split,), final_test=split == "test")
    d = d.merge(pd.read_parquet(root / "reviews.parquet", columns=["review_id", "user_id", "timestamp"]), on="review_id")
    d = d.merge(pd.read_parquet(root / "feat_behavior.parquet", columns=["review_id", "beh_n_reviews"]), on="review_id")
    n = len(d)
    d = d.merge(s, on="review_id", validate="1:1")
    if not len(d) == n == len(s):
        raise ValueError(f"điểm không khớp {dataset}/{split}")
    nyc = pd.read_parquet(INTERIM / "yelpnyc" / "reviews.parquet", columns=["user_id"])["user_id"].unique()
    subsets = {"toàn bộ vùng": d, "cùng thời kỳ Test NYC": d[d["timestamp"] >= TEST_START],
               "user không có ở NYC": d[~d["user_id"].isin(nyc)]}

    tables, points = [], []
    for sub, g in subsets.items():
        if not g["label"].nunique() == 2:
            print(f"bỏ qua '{sub}': {len(g)} review, không đủ hai lớp")
            continue
        y = g["label"].astype(int).to_numpy()
        for short in ALGORITHMS:
            score = {m: g[f"{short} {m}"].to_numpy(float) for m in models}
            t = bootstrap_compare(y, score, groups=g["user_id"], baseline={m: LADDER[m][1] for m in models})
            t.insert(0, "subset", sub)
            t.insert(1, "algorithm", short)
            tables.append(t.assign(n_reviews=len(g), filter_rate=y.mean(), ap_over_rate=t["ap"] / y.mean()))
            for m in models:
                cut = find_best_threshold(yv, val[f"{short} {m}"])[0]
                r = compute_all_metrics(y, score[m], k_values=K, threshold=cut)
                points.append({"subset": sub, "algorithm": short, "model": m, "threshold_from_val": cut,
                               "flagged": (score[m] >= cut).mean()}
                              | {k: r[k] for k in ("f1_binary", "precision_binary", "recall_binary")}
                              | {f"precision@{k}": r[f"precision@{k}"] for k in K})
    show(pd.concat(tables), "comparison", write)
    show(pd.DataFrame(points), "operating_point", write)

    rows = []
    for by, key in (("số review của user", pd.cut(d["beh_n_reviews"], USER[0], labels=USER[1])),
                    ("năm", d["timestamp"].dt.year.clip(2009, 2014))):         # năm ít review gộp vào hai đầu
        for name, g in d.groupby(key, observed=True):
            for m in models:
                r = compute_all_metrics(g["label"].astype(int), g[f"LightGBM {m}"], k_values=[])
                rows.append({"by": by, "group": name, "n_reviews": len(g), "filter_rate": g["label"].mean(),
                             "model": m, "ap": r["average_precision"], "auc": r["auc_roc"]})
    show(pd.DataFrame(rows), "segments", write)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        return report(predict("val", ["M1"]), "yelpnyc", "val", ["M1"], write=False)
    if not a.reuse:
        if SCORES.exists():
            raise SystemExit(f"{SCORES} đã có: chỉ chạy một lần. Dùng --reuse để lập lại bảng.")
        predict("test", list(LADDER), "yelpzip_other").to_parquet(SCORES, index=False)
    report(pd.read_parquet(SCORES), "yelpzip_other", "test", list(LADDER), write=True)


if __name__ == "__main__":
    main()
