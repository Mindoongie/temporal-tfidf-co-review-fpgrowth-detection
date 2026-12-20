"""Bước 3 cho P1, P2 và P4: tính đặc trưng, ghi feat_<nhánh>.parquet. Không đọc nhãn.

    python scripts/make_features.py behavior                       # bộ chính
    python scripts/make_features.py text --dataset yelpnyc_dev     # bộ phát triển
    python scripts/make_features.py anomaly                        # bộ chính
"""
import argparse
import time

import _bootstrap  # noqa: F401

from src.anomaly import AnomalyFeatureExtractor, temporal_features
from src.behavior import behavior_features
from src.data.config import PROJECT_ROOT
from src.data.dataset import load_reviews, save_features
from src.text.near_duplicates import near_duplicate_pairs
from src.text.preprocess import clean_text
from src.text.text_features import TextFeatureExtractor


def text_features(r, dataset):
    clean = [clean_text(t) for t in r["text"]]
    train = (r["split"] == "train").to_numpy()
    ext = TextFeatureExtractor().fit(r[train], [c for c, t in zip(clean, train) if t])
    pairs = near_duplicate_pairs(r, clean)
    ids = r["review_id"].to_numpy()                     # để scripts/analyze_text.py dùng lại
    (PROJECT_ROOT / "outputs").mkdir(exist_ok=True)
    pairs.assign(review_id_1=ids[pairs["i"]], review_id_2=ids[pairs["j"]]).drop(columns=["i", "j"]).to_parquet(
        PROJECT_ROOT / "outputs" / f"near_duplicate_pairs_{dataset}.parquet", index=False)
    print(f"{len(pairs):,} cặp gần trùng", flush=True)
    return ext.transform(r, clean, pairs)


def anomaly_features(r):
    tmp = temporal_features(r)
    train = (r["split"] == "train").to_numpy()
    ext = AnomalyFeatureExtractor().fit(r.loc[train], tmp.loc[train])
    return ext.transform(r, tmp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("branch", choices=["behavior", "text", "anomaly"])
    ap.add_argument("--dataset", default="yelpnyc", choices=["yelpnyc", "yelpnyc_dev"])
    a = ap.parse_args()
    t0, r = time.time(), load_reviews(a.dataset)
    if a.branch == "behavior":
        df = behavior_features(r)
    elif a.branch == "text":
        df = text_features(r, a.dataset)
    else:
        df = anomaly_features(r)
    save_features(df, a.branch, a.dataset)
    print(f"xong sau {time.time() - t0:.0f} giây")
