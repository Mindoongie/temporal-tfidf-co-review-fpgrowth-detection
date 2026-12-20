"""
Hai mô hình Logistic Regression và LightGBM, dùng chung cho bảng đặc trưng của mọi nhánh (thang M1–M5).

Giá trị thiếu (NaN) mang thông tin, ví dụ user chưa có review nào khác, nên không điền 0:
  * LightGBM nhận thẳng NaN.
  * LR: nén thang đo bằng sign(x)·log(1+|x|) vì các cột đếm có đuôi rất dài, điền trung vị của Train kèm cột báo
    "thiếu", rồi chuẩn hóa. Trung vị và độ lệch chuẩn chỉ fit trên dữ liệu train truyền vào.
"""

import os
from typing import Any, Dict, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


def _matrix(X: pd.DataFrame, names: list, log: bool = False) -> np.ndarray:
    A = X[names].to_numpy(dtype=np.float32, na_value=np.nan)
    if np.isinf(A).any():
        raise ValueError("bảng đặc trưng có giá trị vô cùng, thay bằng NaN trước khi train")
    if log:
        B = np.abs(A)
        A = np.copysign(np.log1p(B, out=B), A, out=B)
    return A


class _LrScaler:
    """Điền trung vị, thêm cột báo thiếu, chuẩn hóa. Làm từng cột nên chỉ tốn thêm một bản sao của bảng."""

    def fit(self, A: np.ndarray) -> "_LrScaler":
        self.missing_ = [j for j in range(A.shape[1]) if np.isnan(A[:, j]).any()]
        self.median_ = np.array([np.nanmedian(A[:, j]) if not np.isnan(A[:, j]).all() else 0.0
                                 for j in range(A.shape[1])], dtype=np.float32)
        Z = self._fill(A)
        self.mean_, std = Z.mean(axis=0, dtype=np.float64), Z.std(axis=0, dtype=np.float64)
        self.scale_ = np.where(std > 0, std, 1.0)
        return self

    def _fill(self, A: np.ndarray) -> np.ndarray:
        Z = np.empty((len(A), A.shape[1] + len(self.missing_)), dtype=np.float32)
        Z[:, :A.shape[1]] = A
        for k, j in enumerate(self.missing_):
            Z[:, A.shape[1] + k] = np.isnan(A[:, j])
        for j, m in enumerate(self.median_):
            Z[np.isnan(Z[:, j]), j] = m
        return Z

    def transform(self, A: np.ndarray) -> np.ndarray:
        Z = self._fill(A)
        Z -= self.mean_.astype(np.float32)
        Z /= self.scale_.astype(np.float32)
        return Z


def train_baseline(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    model_type: str = 'lightgbm',
    model_params: Optional[Dict] = None,
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Huấn luyện mô hình bảng baseline (LightGBM hoặc Logistic Regression).
    """
    if model_params is None:
        model_params = {}

    feature_names = list(X_train.columns)
    X_arr = _matrix(X_train, feature_names, log=model_type == 'logistic_regression')
    y = np.asarray(y_train).astype(int)

    if len(np.unique(y)) < 2:
        raise ValueError("y_train phải chứa cả 2 lớp (0 và 1) để huấn luyện.")

    scaler = None
    actual_type = model_type

    if model_type == 'lightgbm':
        if not HAS_LIGHTGBM:
            raise ImportError("LightGBM chưa được cài đặt trong môi trường Python.")
        print(f"[Train] Huấn luyện LightGBM ({len(X_arr):,} samples, {X_arr.shape[1]} features)...")
        params = {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'min_child_samples': 20,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'class_weight': 'balanced',
            'random_state': 42,
            'verbose': -1,
            'n_jobs': -1,
        }
        params.update(model_params)
        model = lgb.LGBMClassifier(**params)
        # Truyền DataFrame với tên cột chuẩn để giữ feature names
        X_fit = pd.DataFrame(X_arr, columns=feature_names)
        model.fit(X_fit, y)

    elif model_type == 'logistic_regression':
        print(
            f"[Train] Huấn luyện Logistic Regression ({len(X_arr):,} samples, "
            f"{X_arr.shape[1]} features)..."
        )
        scaler = _LrScaler().fit(X_arr)
        X_scaled = scaler.transform(X_arr)
        params = {
            'C': 1.0,
            'max_iter': 1000,
            'class_weight': 'balanced',
            'solver': 'lbfgs',
            'random_state': 42,
        }
        params.update(model_params)
        model = LogisticRegression(**params)
        model.fit(X_scaled, y)
    else:
        raise ValueError(
            f"model_type không hỗ trợ: {model_type!r}. "
            "Chọn 'lightgbm' hoặc 'logistic_regression'."
        )

    result = {
        'model': model,
        'scaler': scaler,
        'model_type': actual_type,
        'feature_names': feature_names,
        'n_train_samples': len(X_arr),
    }

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(result, save_path)
        print(f"[Train] Model đã lưu → {save_path}")

    return result


def predict_baseline(
    model_dict: Dict[str, Any],
    X: pd.DataFrame,
) -> np.ndarray:
    """Điểm dự đoán lớp 1 (bị bộ lọc Yelp ẩn). Chỉ dùng để xếp hạng: class_weight=balanced làm lệch xác suất."""
    model = model_dict['model']
    scaler = model_dict['scaler']
    feature_names = model_dict['feature_names']

    X_arr = _matrix(X, feature_names, log=model_dict['model_type'] == 'logistic_regression')

    if scaler is not None:
        X_in = scaler.transform(X_arr)
    elif model_dict['model_type'] == 'lightgbm':
        X_in = pd.DataFrame(X_arr, columns=feature_names)
    else:
        X_in = X_arr

    return model.predict_proba(X_in)[:, 1]


def feature_importance(model_dict: Dict[str, Any]) -> pd.Series:
    """LightGBM: phần đóng góp (tổng bằng 1) theo gain. LR: hệ số trên đặc trưng đã chuẩn hóa, giữ dấu.

    Với LR, cột báo thiếu có tên `missing:<đặc trưng>`.
    """
    model, names = model_dict['model'], model_dict['feature_names']
    if model_dict['model_type'] == 'lightgbm':
        gain = model.booster_.feature_importance('gain')
        return pd.Series(gain / gain.sum(), index=names).sort_values(ascending=False)
    miss = model_dict['scaler'].missing_
    coef = pd.Series(model.coef_[0], index=names + [f"missing:{names[i]}" for i in miss])
    return coef.sort_values(key=np.abs, ascending=False)
