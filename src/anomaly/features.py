"""P4: bảng đặc trưng bất thường và thời gian đầy đủ (20 cột `tmp_*` + 4 cột `ano_*`).

    from src.data.dataset import load_reviews, save_features
    r = load_reviews()
    ext = AnomalyFeatureExtractor().fit(r[r["split"] == "train"])
    save_features(ext.transform(r), "anomaly")

Không dùng nhãn. Các bộ dò bất thường (Isolation Forest, LOF `novelty=True`) chỉ fit trên Train.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .novelty import score_novelty, train_novelty_detector
from .temporal import TEMPORAL_FEATURES, temporal_features

ANOMALY_SCORE_FEATURES: dict[str, str] = {
    "ano_iforest_score": "Điểm bất thường Isolation Forest trên toàn bộ cột tmp_* (fit trên Train)",
    "ano_iforest_burst": "Điểm bất thường Isolation Forest trên nhóm cột đột biến nhà hàng tmp_prd_* (fit trên Train)",
    "ano_lof_score": "Điểm bất thường LOF novelty=True trên toàn bộ cột tmp_* (fit trên Train)",
    "ano_combined_score": "Trung bình điểm percentile của Isolation Forest và LOF trên tmp_*",
}

FEATURES: dict[str, str] = {**TEMPORAL_FEATURES, **ANOMALY_SCORE_FEATURES}
BURST_COLS: list[str] = [c for c in TEMPORAL_FEATURES if c.startswith("tmp_prd_")]
ALL_TMP_COLS: list[str] = list(TEMPORAL_FEATURES)


class AnomalyFeatureExtractor:
    def __init__(
        self,
        seed: int = 42,
        n_estimators: int = 200,
        iforest_max_samples: int = 4096,
        lof_max_samples: int = 10_000,
        lof_neighbors: int = 30,
    ):
        self.seed = seed
        self.n_estimators = n_estimators
        self.iforest_max_samples = iforest_max_samples
        self.lof_max_samples = lof_max_samples
        self.lof_neighbors = lof_neighbors
        self.iforest_all_: dict | None = None
        self.iforest_burst_: dict | None = None
        self.lof_all_: dict | None = None

    def fit(self, train: pd.DataFrame, temporal_train: pd.DataFrame | None = None) -> "AnomalyFeatureExtractor":
        """Chỉ nhận review thuộc Train: có cột `split` mà lẫn tập khác thì báo lỗi."""
        if "split" in train.columns and not (train["split"] == "train").all():
            raise ValueError("AnomalyFeatureExtractor.fit chỉ nhận review thuộc Train")
        tmp = temporal_features(train) if temporal_train is None else temporal_train
        if len(tmp) != len(train):
            raise ValueError(f"temporal_train ({len(tmp)}) không khớp số dòng train ({len(train)})")

        if_params = {
            "n_estimators": self.n_estimators,
            "max_samples": min(self.iforest_max_samples, len(tmp)),
            "random_state": self.seed,
            "n_jobs": 1,
        }
        lof_params = {
            "n_neighbors": min(self.lof_neighbors, max(1, min(self.lof_max_samples, len(tmp)) - 1)),
            "max_samples": self.lof_max_samples,
            "random_state": self.seed,
            "algorithm": "brute",
            "n_jobs": 1,
        }
        self.iforest_all_ = train_novelty_detector(tmp[ALL_TMP_COLS], method="isolation_forest", params=if_params)
        self.iforest_burst_ = train_novelty_detector(tmp[BURST_COLS], method="isolation_forest", params=if_params)
        self.lof_all_ = train_novelty_detector(tmp[ALL_TMP_COLS], method="lof", params=lof_params)
        return self

    def transform(self, reviews: pd.DataFrame, temporal_df: pd.DataFrame | None = None) -> pd.DataFrame:
        if self.iforest_all_ is None or self.iforest_burst_ is None or self.lof_all_ is None:
            raise RuntimeError("Cần gọi fit() trước khi gọi transform().")
        tmp = temporal_features(reviews) if temporal_df is None else temporal_df.reset_index(drop=True)
        if len(tmp) != len(reviews):
            raise ValueError(f"temporal_df ({len(tmp)}) không khớp số dòng reviews ({len(reviews)})")

        out = tmp[["review_id"] + ALL_TMP_COLS].copy()
        s_if = score_novelty(self.iforest_all_, tmp)
        s_burst = score_novelty(self.iforest_burst_, tmp)
        s_lof = score_novelty(self.lof_all_, tmp)
        out["ano_iforest_score"] = s_if.astype(np.float32)
        out["ano_iforest_burst"] = s_burst.astype(np.float32)
        out["ano_lof_score"] = s_lof.astype(np.float32)
        out["ano_combined_score"] = (0.5 * (s_if + s_lof)).astype(np.float32)
        return out[["review_id"] + list(FEATURES)]
