"""P4: phát hiện bất thường bằng Isolation Forest / LOF ``novelty=True``.

Huấn luyện bộ dò bất thường **chỉ trên Train (không dùng nhãn)** rồi chấm điểm review mới.
Điểm càng cao càng bất thường (càng nghi ngờ).

Module cố ý tách khỏi ``baseline.py`` để không trộn mô hình có nhãn với mô hình
không nhãn. Mặc định chọn các cột tiền tố ``tmp_`` của P4 (không còn lấy cột P3/P5).
Giá trị ``±inf`` được đổi thành ``NaN``, tùy chọn nén đuôi bằng ``sign(x)·log1p(|x|)``,
điền trung vị của Train, rồi chuẩn hóa bằng ``StandardScaler`` fit trên Train.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

DEFAULT_PREFIXES: tuple[str, ...] = ("tmp_",)
SUPPORTED_METHODS: tuple[str, ...] = ("isolation_forest", "lof")
DEFAULT_LOF_MAX_SAMPLES: int = 10_000
DEFAULT_LOF_CAL_SAMPLES: int = 20_000


def select_feature_columns(
    df: pd.DataFrame,
    prefixes: Iterable[str] = DEFAULT_PREFIXES,
) -> list[str]:
    """Chọn cột theo tiền tố, bỏ cột định danh/thời gian."""
    prefixes = tuple(prefixes)
    blocked = {"review_id", "snapshot_id"}
    cols = [
        c for c in df.columns
        if c not in blocked and any(c.startswith(p) for p in prefixes)
    ]
    if not cols:
        raise ValueError(
            "Không tìm thấy cột nào theo tiền tố "
            f"{prefixes!r} trong {list(df.columns)[:20]}..."
        )
    return cols


def _raw_matrix(df: pd.DataFrame, feature_names: list[str], log_transform: bool) -> np.ndarray:
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột đặc trưng khi chấm bất thường: {missing[:10]}")
    X = df[feature_names].to_numpy(dtype=np.float32, copy=True, na_value=np.nan)
    X[np.isinf(X)] = np.nan
    if log_transform:
        abs_x = np.abs(X)
        X = np.copysign(np.log1p(abs_x, out=abs_x), X, out=abs_x)
    return X


def _fill_medians(X: np.ndarray, medians: np.ndarray) -> np.ndarray:
    nan_rows, nan_cols = np.nonzero(np.isnan(X))
    if nan_rows.size:
        X[nan_rows, nan_cols] = medians[nan_cols]
    return X


def _decision_batched(model: Any, X_scaled: np.ndarray, chunk_size: int = 10_000) -> np.ndarray:
    n = len(X_scaled)
    if n == 0:
        return np.empty(0, dtype=float)
    if n <= chunk_size:
        return -np.asarray(model.decision_function(X_scaled), dtype=float)
    out = np.empty(n, dtype=float)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        out[start:stop] = -np.asarray(model.decision_function(X_scaled[start:stop]), dtype=float)
    return out


def train_novelty_detector(
    X_train: pd.DataFrame,
    method: str = "isolation_forest",
    params: dict[str, Any] | None = None,
    log_transform: bool = True,
) -> dict[str, Any]:
    """Fit bộ dò bất thường trên Train (không dùng nhãn).

    Parameters
    ----------
    X_train : DataFrame
        Ma trận đặc trưng của Train; cột được giữ nguyên thứ tự.
    method : {"isolation_forest", "lof"}
    params : dict
        Ghi đè tham số mặc định của sklearn. Với ``lof``, hỗ trợ thêm
        ``max_samples`` (mặc định 10.000) và ``random_state`` (mặc định 42)
        để lấy mẫu con cố định khi Train lớn.
    log_transform : bool
        Có nén đuôi ``sign(x)·log1p(|x|)`` trước khi điền trung vị và chuẩn hóa hay không.
    """
    method = str(method).lower()
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"method không hỗ trợ: {method!r}. Chọn {SUPPORTED_METHODS}."
        )
    feature_names = list(X_train.columns)
    if not feature_names:
        raise ValueError("X_train không có cột đặc trưng.")
    if len(X_train) < 2:
        raise ValueError("Cần ít nhất 2 mẫu Train để fit bộ dò bất thường.")

    X = _raw_matrix(X_train, feature_names, log_transform=log_transform)
    medians = np.array(
        [
            float(np.nanmedian(X[:, j])) if not np.isnan(X[:, j]).all() else 0.0
            for j in range(X.shape[1])
        ],
        dtype=np.float32,
    )
    X = _fill_medians(X, medians)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32, copy=False)

    p = dict(params or {})
    if method == "isolation_forest":
        defaults: dict[str, Any] = {
            "n_estimators": 200,
            "max_samples": min(4096, len(X_scaled)),
            "contamination": "auto",
            "random_state": 42,
            "n_jobs": 1,
        }
        defaults.update(p)
        model = IsolationForest(**defaults)
        model.fit(X_scaled)
        train_raw = _decision_batched(model, X_scaled)
    else:
        max_samples = p.pop("max_samples", DEFAULT_LOF_MAX_SAMPLES)
        cal_samples = p.pop("cal_samples", DEFAULT_LOF_CAL_SAMPLES)
        random_state = int(p.pop("random_state", 42))
        rng = np.random.default_rng(random_state)

        if max_samples is not None and len(X_scaled) > int(max_samples):
            fit_n = int(max_samples)
            perm = rng.permutation(len(X_scaled))
            fit_idx = perm[:fit_n]
            rest_idx = perm[fit_n:]
            X_fit = X_scaled[fit_idx]
            cal_idx = rest_idx[: min(int(cal_samples), len(rest_idx))]
            X_cal = X_scaled[cal_idx] if len(cal_idx) > 0 else None
        else:
            X_fit = X_scaled
            X_cal = None

        defaults = {
            "n_neighbors": min(30, max(1, len(X_fit) - 1)),
            "contamination": "auto",
            "novelty": True,
            "algorithm": "brute",
            "n_jobs": 1,
        }
        defaults.update(p)
        # ``novelty`` phải là True để dùng được trên dữ liệu mới.
        defaults["novelty"] = True
        model = LocalOutlierFactor(**defaults)
        model.fit(X_fit)
        if X_cal is not None:
            train_raw = _decision_batched(model, X_cal)
        else:
            # Dùng chính negative_outlier_factor_ để khớp phân bố khi không tách mẫu con
            train_raw = -(np.asarray(model.negative_outlier_factor_, dtype=float) - float(model.offset_))

    return {
        "model": model,
        "scaler": scaler,
        "medians": medians,
        "log_transform": bool(log_transform),
        "method": method,
        "feature_names": feature_names,
        "n_train_samples": int(len(X_train)),
        "n_fit_samples": int(len(X_fit)) if method == "lof" else int(len(X_train)),
        "train_scores_sorted": np.sort(train_raw),
    }


def score_novelty_raw(
    detector: dict[str, Any],
    X: pd.DataFrame,
    chunk_size: int = 10_000,
) -> np.ndarray:
    """Điểm bất thường thô (``-decision_function``), lớn hơn = đáng ngờ hơn."""
    feature_names = detector["feature_names"]
    log_transform = bool(detector.get("log_transform", False))
    X_arr = _raw_matrix(X, feature_names, log_transform=log_transform)
    medians = detector.get("medians")
    if medians is not None:
        X_arr = _fill_medians(X_arr, np.asarray(medians, dtype=np.float32))
    else:
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
    X_scaled = detector["scaler"].transform(X_arr).astype(np.float32, copy=False)
    return _decision_batched(detector["model"], X_scaled, chunk_size=chunk_size)


def score_novelty(
    detector: dict[str, Any],
    X: pd.DataFrame,
    chunk_size: int = 10_000,
) -> np.ndarray:
    """Chấm điểm bất thường đã hiệu chuẩn percentile theo phân bố Train.

    Giá trị trong ``[0, 1]``: 0,95 nghĩa là bất thường hơn 95% review Train.
    Phép biến đổi đơn điệu nên AUC/AP theo thứ hạng không đổi, nhưng tránh được
    hiện tượng LOF/Isolation Forest trả về điểm thô cực lớn trên vector trùng
    hoặc zero-inflated. Điểm vẫn **không phải xác suất**.
    """
    train_scores = np.asarray(detector.get("train_scores_sorted", []), dtype=float)
    raw = score_novelty_raw(detector, X, chunk_size=chunk_size)
    if train_scores.size == 0:
        return raw
    calibrated = np.searchsorted(train_scores, raw, side="right") / float(train_scores.size)
    return np.clip(calibrated, 0.0, 1.0)
