"""P2: chọn cách biểu diễn nội dung văn bản, CHỈ trên Train. Ghi results/text_representation.csv.

Cắt Train theo thời gian: 80% tuần đầu để fit và train, 20% cuối để so. Validation để dành cho phần báo cáo, nên
con số ở scripts/analyze_text.py không bị đẹp lên do đã chọn trên chính nó.
"""
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.config import PROJECT_ROOT
from src.data.dataset import INTERIM, load_labels, load_reviews
from src.eval.baseline import predict_baseline, train_baseline
from src.text.near_duplicates import FEATURES as DUP
from src.text.preprocess import clean_text
from src.text.text_features import STYLE, TextFeatureExtractor


def main() -> None:
    r = load_reviews()
    r = r[r["split"] == "train"].reset_index(drop=True)
    y = r[["review_id"]].merge(load_labels(splits=("train",)), on="review_id")["label"].to_numpy(dtype=int)
    cut = r["snapshot_id"].iloc[int(len(r) * 0.8)]
    fit = (r["snapshot_id"] < cut).to_numpy()
    print(f"Train trong: tới trước tuần {cut}, {fit.sum():,} review; so trên {(~fit).sum():,} review", flush=True)
    clean = [clean_text(t) for t in r["text"]]
    ext = TextFeatureExtractor(n_terms=500, svd_components=200).fit(r[fit], [c for c, f in zip(clean, fit) if f])
    F = ext.transform(r, clean).drop(columns="review_id")
    beh = pd.read_parquet(INTERIM / "yelpnyc" / "feat_behavior.parquet").set_index("review_id").loc[r["review_id"]]
    beh = beh.reset_index(drop=True)
    rows = []

    def add(name, model, n, s):
        rows.append({"representation": name, "model": model, "n_features": n,
                     "ap": average_precision_score(y[~fit], s), "auc": roc_auc_score(y[~fit], s)})
        print(rows[-1], flush=True)

    full = LogisticRegression(C=1.0, max_iter=300, class_weight="balanced")       # trần của LR trên toàn bộ từ vựng
    for C in (0.03, 0.3):
        full.set_params(C=C).fit(ext.tfidf_.transform([c for c, f in zip(clean, fit) if f]), y[fit])
        add(f"TF-IDF thưa 20.000 từ, C={C}", "LR", len(ext.tfidf_.vocabulary_),
            full.predict_proba(ext.tfidf_.transform([c for c, f in zip(clean, fit) if not f]))[:, 1])
    del clean, r, ext
    base = list(STYLE)
    svd = lambda k: [f"txt_svd_{i:03d}" for i in range(k)]
    variants = {"phong cách": base, "phong cách + gần trùng": base + list(DUP),
                "+ 500 từ TF-IDF": base + list(DUP) + [c for c in F if c.startswith("txt_w_")],
                "+ SVD 50": base + list(DUP) + svd(50), "+ SVD 100": base + list(DUP) + svd(100),
                "+ SVD 200": base + list(DUP) + svd(200)}
    for name, cols in variants.items():
        for p1 in (False, True):
            X = pd.concat([F[cols], beh], axis=1) if p1 else F[cols]
            for kind, short in (("logistic_regression", "LR"), ("lightgbm", "LightGBM")):
                m = train_baseline(X[fit], y[fit], kind)
                add(name + (" | có P1" if p1 else ""), short, X.shape[1], predict_baseline(m, X[~fit]))
    t = pd.DataFrame(rows)
    (PROJECT_ROOT / "results").mkdir(exist_ok=True)
    t.to_csv(PROJECT_ROOT / "results" / "text_representation.csv", index=False, encoding="utf-8", float_format="%.4f")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
