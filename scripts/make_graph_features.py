"""Tạo feat_graph.parquet cho bộ phát triển, bộ chính, hoặc vùng ngoài NYC (bước 6)."""
import argparse

import _bootstrap  # noqa: F401
from src.data.dataset import load_reviews, save_features
from src.graph.features import graph_features


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["yelpnyc_dev", "yelpnyc", "yelpzip_other"], default="yelpnyc_dev")
    name = parser.parse_args().dataset
    save_features(graph_features(load_reviews(name)), "graph", name)
