"""P5: bơm nhóm cấu kết giả lập vào Validation và đánh giá việc tìm lại nhóm trên nhiều seed. Không chấm Test.

    python scripts/evaluate_group_recovery.py --dataset yelpnyc --workers 3   # khoảng 5 phút
    python scripts/evaluate_group_recovery.py --dataset yelpnyc_dev           # thử nhanh

Ngưỡng ghép được chọn trên seed hiệu chỉnh, số liệu báo cáo lấy từ seed khác. Seed, lưới ngưỡng và tiêu chí chọn nằm
trong configs/synthetic.yaml. Kết quả ghi vào outputs/graph_recovery/<bộ>/, ý nghĩa các bảng ở
docs/restaurant_graph_features.md.
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from src.data.config import PROJECT_ROOT, load_config
from src.eval.graph_recovery import run_experiment


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["yelpnyc", "yelpnyc_dev"], required=True)
    ap.add_argument("--workers", type=int, default=1, help="số seed chạy cùng lúc")
    ap.add_argument("--output-dir", default=None, help="mặc định outputs/graph_recovery/<bộ>")
    ap.add_argument("--synthetic-config", default="configs/synthetic.yaml")
    a = ap.parse_args()
    run_experiment(a.dataset, load_config(a.synthetic_config),
                   Path(a.output_dir or PROJECT_ROOT / "outputs" / "graph_recovery" / a.dataset), a.workers)
