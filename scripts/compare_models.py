"""Bước 5: ghép 5 nhánh, train LR và LightGBM trên Train, so sánh trên Validation. Ghi results/models_*.csv.

    python scripts/compare_models.py            # train 28 mô hình rồi chấm
    python scripts/compare_models.py --reuse    # chấm lại từ điểm đã lưu trong outputs/, không train
    python scripts/compare_models.py --seeds    # chỉ train lại LightGBM M2-M5 với seed khác, đo độ ngẫu nhiên khi train

Không đọc nhãn Test. Mọi bộ đặc trưng dùng chung tham số mặc định trong src/eval/baseline.py, nên chênh lệch AP
là do đặc trưng chứ không do chỉnh tham số.
"""
import _bootstrap  # noqa: F401

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data.config import PROJECT_ROOT
from src.data.dataset import INTERIM, load_features, load_labels
from src.data.schema import FEATURE_PREFIXES
from src.eval.baseline import feature_importance, predict_baseline, train_baseline
from src.eval.metrics import bootstrap_compare, compute_all_metrics

OUT = PROJECT_ROOT / "results"
SCORES = PROJECT_ROOT / "outputs" / "val_scores_models.parquet"
BRANCH = dict(zip(("P1", "P2", "P3", "P4", "P5"), ("behavior", "text", "patterns", "anomaly", "graph")))
ALGORITHMS = {"LR": "logistic_regression", "LightGBM": "lightgbm"}
# phép thử, mô hình: (các nhánh, mốc để tính chênh lệch AP)
LADDER = {"M1": (("P1",), None), "M2": (("P1", "P2"), "M1"), "M3": (("P1", "P2", "P3"), "M2"),
          "M4": (("P1", "P2", "P3", "P4"), "M3"), "M5": (("P1", "P2", "P3", "P4", "P5"), "M4")}
DROP = {f"M5 bỏ {p}": (tuple(q for q in BRANCH if q != p), "M5") for p in BRANCH}
ON_P1 = {f"P1+{p}": (("P1", p), "M1") for p in ("P3", "P4", "P5")}              # P1+P2 là M2
ON_P12 = {f"P1+P2+{p}": (("P1", "P2", p), "M2") for p in ("P4", "P5")}          # P1+P2+P3 là M3
MODELS = LADDER | DROP | ON_P1 | ON_P12
TESTS = {"thang M1-M5": LADDER, "bỏ từng nhánh": DROP, "P1 + từng nhánh": ON_P1, "P1+P2 + từng nhánh": ON_P12}
USER = ([0, 1, 2, 9, np.inf], ["1 review", "2 review", "3-9 review", "từ 10 review"])


def save(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"models_{name}.csv", index=False, encoding="utf-8", float_format="%.4f")
    print(f"\n== {name}\n{df.head(40).round(4).to_string(index=False)}", flush=True)


def branch_of(col: str) -> str:
    return next(p for p, b in BRANCH.items() if col.startswith(FEATURE_PREFIXES[b]))


def load() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, dict[str, list[str]]]:
    """Đặc trưng Train, đặc trưng Validation, nhãn Train, nhãn Validation, tên cột của từng nhánh."""
    x, y = load_features(), load_labels()
    if not (x["review_id"].array == y["review_id"].array).all():
        raise ValueError("đặc trưng và nhãn lệch thứ tự review")
    cols = {p: [c for c in x.columns[2:] if branch_of(c) == p] for p in BRANCH}
    print("số cột:", {p: len(c) for p, c in cols.items()}, flush=True)
    train = (x["split"] == "train").to_numpy()
    label = y["label"].astype(int).to_numpy()
    return x[train], x[~train], label[train], label[~train], cols


def seeds(values: tuple[int, ...] = (42, 1, 2, 3)) -> None:
    """Chênh lệch AP giữa M2-M5 có lớn hơn dao động do seed của LightGBM không? 42 là seed của bảng chính."""
    tr, va, target, y, cols = load()
    rows = []
    for m in ("M2", "M3", "M4", "M5"):
        use = [c for p in LADDER[m][0] for c in cols[p]]
        for seed in values:
            model = train_baseline(tr[use], target, "lightgbm", {"random_state": seed})
            rows.append({"model": m, "seed": seed, "ap": average_precision_score(y, predict_baseline(model, va[use]))})
    t = pd.DataFrame(rows).pivot(index="seed", columns="model", values="ap").loc[list(values)]
    save(t.reset_index(), "seeds")


def train_all() -> pd.DataFrame:
    """Điểm Validation của mọi mô hình. Bộ đặc trưng giống nhau (M4 và M5 bỏ P5) chỉ train một lần."""
    tr, va, target, _, cols = load()
    out = va[["review_id"]].reset_index(drop=True)
    done: dict[tuple, str] = {}
    for short, kind in ALGORITHMS.items():
        for model, (branches, _) in MODELS.items():
            name, key = f"{short} {model}", (short, branches)
            if key in done:
                out[name] = out[done[key]]
                continue
            start, use = time.time(), [c for p in branches for c in cols[p]]
            m = train_baseline(tr[use], target, kind)
            out[name] = predict_baseline(m, va[use])
            done[key] = name
            print(f"{name}: {time.time() - start:.0f} giây", flush=True)
            if model == "M5":
                imp = feature_importance(m).rename("value").rename_axis("feature").reset_index()
                base = imp["feature"].str.removeprefix("missing:")
                save(imp.assign(branch=base.map(branch_of)), f"importance_{short.lower()}")
    SCORES.parent.mkdir(exist_ok=True)
    out.to_parquet(SCORES, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reuse", action="store_true", help="dùng điểm đã lưu trong outputs/, không train lại")
    ap.add_argument("--seeds", action="store_true", help="chỉ đo dao động do seed của LightGBM")
    args = ap.parse_args()
    if args.seeds:
        return seeds()
    s = pd.read_parquet(SCORES) if args.reuse else train_all()

    root = INTERIM / "yelpnyc"
    user = pd.read_parquet(root / "reviews.parquet", columns=["review_id", "user_id"])
    seen = pd.read_parquet(root / "feat_behavior.parquet", columns=["review_id", "beh_n_reviews"])
    va = load_labels(splits=("val",)).merge(user, on="review_id").merge(seen, on="review_id")
    va = va.merge(s, on="review_id", validate="1:1")
    if len(va) != len(s):
        raise ValueError("điểm đã lưu không khớp Validation, chạy lại không kèm --reuse")
    y, rate = va["label"].astype(int).to_numpy(), va["label"].mean()

    tables, points = [], []
    for short in ALGORITHMS:
        score = {m: va[f"{short} {m}"].to_numpy(float) for m in MODELS}
        t = bootstrap_compare(y, score, groups=va["user_id"], baseline={m: b for m, (_, b) in MODELS.items()})
        t.insert(0, "algorithm", short)
        t.insert(1, "test", t["model"].map({m: k for k, ms in TESTS.items() for m in ms}))
        t.insert(3, "features", t["model"].map({m: "+".join(b) for m, (b, _) in MODELS.items()}))
        t.insert(4, "compared_to", t["model"].map({m: b for m, (_, b) in MODELS.items()}))
        tables.append(t.assign(filter_rate=rate))
        points += [{"algorithm": short, "model": m} | compute_all_metrics(
            y, score[m], k_values=[500, 1000, 5000], tune_threshold=True) for m in LADDER]
    save(pd.concat(tables), "comparison")
    save(pd.DataFrame(points)[["algorithm", "model", "best_threshold", "f1_at_best_threshold",
                               "precision_at_best_threshold", "recall_at_best_threshold", "precision@500",
                               "precision@1000", "precision@5000", "recall@5000"]], "operating_point")

    rows = []
    for name, g in va.groupby(pd.cut(va["beh_n_reviews"], USER[0], labels=USER[1]), observed=True).groups.items():
        for m in LADDER:
            r = compute_all_metrics(y[g], va.loc[g, f"LightGBM {m}"], k_values=[])
            rows.append({"user": name, "n_reviews": len(g), "filter_rate": y[g].mean(), "model": m,
                         "ap": r["average_precision"], "auc": r["auc_roc"]})
    save(pd.DataFrame(rows), "segments")


if __name__ == "__main__":
    main()
