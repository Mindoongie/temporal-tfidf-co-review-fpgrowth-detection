"""Lưu mô hình chính đã chốt (LightGBM M2) vào outputs/models/lightgbm_m2.joblib để dùng lại, không phải train.

    python scripts/save_final_model.py

    m = joblib.load("outputs/models/lightgbm_m2.joblib")
    score = predict_baseline(m, X)            # X có đủ các cột m["feature_names"]
    flagged = score >= m["threshold"]         # ngưỡng chọn trên Validation

Chỉ đọc nhãn Train và Validation. Điểm Validation phải trùng bước 5 thì mới ghi file.
"""
import _bootstrap  # noqa: F401

import joblib
import numpy as np
import pandas as pd
from compare_models import SCORES, load

from src.data.config import PROJECT_ROOT

from src.eval.baseline import predict_baseline, train_baseline
from src.eval.metrics import find_best_threshold

if __name__ == "__main__":
    tr, va, target, y, cols = load()
    m = train_baseline(tr[cols["P1"] + cols["P2"]], target, "lightgbm")
    old = pd.read_parquet(SCORES).set_index("review_id").loc[va["review_id"], "LightGBM M2"].to_numpy()
    if np.abs(predict_baseline(m, va) - old).max() > 1e-6:
        raise SystemExit("khác mô hình bước 5, không ghi file")
    m["threshold"] = find_best_threshold(y, old)[0]
    path = PROJECT_ROOT / "outputs" / "models" / "lightgbm_m2.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(m, path)
    back = joblib.load(path)
    assert np.array_equal(predict_baseline(back, va), predict_baseline(m, va))
    print(f"ghi {path}: {len(m['feature_names'])} cột, ngưỡng {m['threshold']:.4f}")
