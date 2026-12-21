"""So sánh điểm xếp hạng nhóm trên Validation, khóa ngưỡng trước khi kiểm tra."""
import argparse

import _bootstrap  # noqa: F401
from src.data.config import PROJECT_ROOT, load_config
from src.eval.graph_ranking import run_ranking


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["yelpnyc_dev", "yelpnyc"], default="yelpnyc_dev")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run_ranking(args.dataset, load_config(PROJECT_ROOT / "configs/synthetic.yaml"),
                PROJECT_ROOT / "outputs" / "graph_ranking" / args.dataset, args.workers)
