"""Bước 3 cho P1, P2, P3, P4: tính đặc trưng, ghi feat_<nhánh>.parquet. Không đọc nhãn.

    python scripts/make_features.py behavior                       # bộ chính
    python scripts/make_features.py patterns                       # kèm 4 bảng nhóm: groups, group_members...
    python scripts/make_features.py text --dataset yelpnyc_dev     # bộ phát triển
    python scripts/make_features.py anomaly                        # bộ chính
"""
import argparse
import time

import _bootstrap  # noqa: F401

from src.anomaly import AnomalyFeatureExtractor, temporal_features
from src.behavior import behavior_features
from src.data.config import PROJECT_ROOT, load_config
from src.data.dataset import INTERIM, load_reviews, save_features
from src.data.io import write_table
from src.patterns.group_features import group_features
from src.patterns.groups import MiningConfig, mine_group_versions, versions_to_tables
from src.patterns.itemsets import PatternExtractor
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


def pattern_features(r, dataset):
    pat = PatternExtractor().fit(r[r["split"] == "train"]).transform(r)
    versions = mine_group_versions(r, MiningConfig(tx=load_config()["mining"]))
    for name, table in versions_to_tables(versions, r).items():
        write_table(table, INTERIM / dataset, name)
        print(f"{name}: {len(table):,} dòng", flush=True)
    return pat.merge(group_features(r, versions), on="review_id", validate="1:1")


def anomaly_features(r, dataset):
    tmp = temporal_features(r)
    train = (r["split"] == "train").to_numpy()
    ext = AnomalyFeatureExtractor().fit(r.loc[train], tmp.loc[train])
    return ext.transform(r, tmp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("branch", choices=["behavior", "text", "patterns", "anomaly"])
    ap.add_argument("--dataset", default="yelpnyc", choices=["yelpnyc", "yelpnyc_dev"])
    a = ap.parse_args()
    t0, r = time.time(), load_reviews(a.dataset)
    make = {"behavior": lambda r, _: behavior_features(r), "text": text_features, "patterns": pattern_features,
            "anomaly": anomaly_features}
    df = make[a.branch](r, a.dataset)
    save_features(df, a.branch, a.dataset)
    print(f"xong sau {time.time() - t0:.0f} giây")
