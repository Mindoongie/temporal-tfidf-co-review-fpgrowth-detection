"""P1: đặc trưng hành vi và số sao của từng review. Không dùng nhãn, không dùng văn bản.

    from src.data.dataset import load_reviews, save_features
    save_features(behavior_features(load_reviews()), "behavior")

Quy tắc tính:
  * Đặc trưng của một review chỉ đọc review có ngày <= Chủ nhật cuối tuần của nó (docs/snapshot.md).
  * Thống kê số sao của user và nhà hàng loại chính review đang xét ("_others"). Nếu không loại, nhà hàng có một
    review luôn có độ lệch bằng 0.
  * Chưa có lịch sử thì để NaN, không điền số trung bình, nên hàm không cần fit gì.
  * Không phá hòa theo review_id hay thứ tự dòng, vì thứ tự đó chứa nhãn (docs/data.md). Review cùng ngày được
    đối xử như nhau.

Không có ở đây vì thuộc nhánh khác: thống kê văn bản (P2), số review của nhà hàng trong 7/30 ngày (P4),
tỷ lệ reviewer mới của nhà hàng (P5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Mô tả dùng luôn cho bảng trong báo cáo. Thứ tự này là thứ tự cột.
FEATURES: dict[str, str] = {
    "raw_rating": "Số sao của review",
    "raw_is_1star": "Review 1 sao",
    "raw_is_5star": "Review 5 sao",
    "beh_n_reviews": "Số review user đã viết, tính tới hết tuần",
    "beh_is_single": "User mới có đúng 1 review tính tới hết tuần",
    "beh_is_first_day": "Review viết trong ngày đầu tiên user hoạt động",
    "beh_days_since_first": "Số ngày từ review đầu tiên của user",
    "beh_days_since_prev": "Số ngày từ ngày hoạt động liền trước của user",
    "beh_n_same_day": "Số review user viết trong cùng ngày",
    "beh_max_per_day": "Số review nhiều nhất user viết trong một ngày",
    "beh_mean_rating_others": "Số sao TB các review khác của user",
    "beh_std_rating_others": "Độ lệch chuẩn số sao các review khác của user",
    "beh_pct_extreme_others": "Tỷ lệ 1 hoặc 5 sao trong các review khác của user",
    "beh_rating_dev_user": "Số sao trừ số sao TB các review khác của user",
    "beh_day_of_week": "Thứ trong tuần (0 = thứ Hai)",
    "beh_is_weekend": "Viết vào cuối tuần",
    "prd_n_reviews": "Số review của nhà hàng tới hết tuần",
    "prd_age_days": "Số ngày từ review đầu tiên của nhà hàng",
    "prd_mean_rating_others": "Số sao TB các review khác của nhà hàng",
    "prd_std_rating_others": "Độ lệch chuẩn số sao các review khác của nhà hàng",
    "prd_pct_extreme_others": "Tỷ lệ 1 hoặc 5 sao trong các review khác của nhà hàng",
    "prd_rating_dev": "Số sao trừ số sao TB của nhà hàng",
    "prd_abs_rating_dev": "Trị tuyệt đối của độ lệch so với nhà hàng",
}


def _asof_week(w: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    """Thống kê số sao của `key` (user/product) cộng dồn tới hết tuần của từng review, loại chính review đó."""
    weekly = w.groupby([key, "week"], sort=True).agg(
        n=("rating", "size"), s=("rating", "sum"), s2=("rating_sq", "sum"), ext=("extreme", "sum"))
    cum = weekly.groupby(level=0).cumsum()
    c = cum.loc[pd.MultiIndex.from_frame(w[[key, "week"]])]
    n, x = c["n"].to_numpy(float), w["rating"].to_numpy(float)
    m = n - 1                                            # số review KHÁC đã thấy
    s, s2 = c["s"].to_numpy(float) - x, c["s2"].to_numpy(float) - x * x
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(m >= 1, s / m, np.nan)
        std = np.where(m >= 2, np.sqrt(np.maximum(s2 - s * s / m, 0) / (m - 1)), np.nan)
        ext = np.where(m >= 1, (c["ext"].to_numpy(float) - w["extreme"].to_numpy(float)) / m, np.nan)
    return pd.DataFrame({f"{prefix}_n_reviews": n, f"{prefix}_mean_rating_others": mean,
                         f"{prefix}_std_rating_others": std, f"{prefix}_pct_extreme_others": ext}, index=w.index)


def behavior_features(reviews: pd.DataFrame) -> pd.DataFrame:
    """`review_id` + các cột trong FEATURES, đúng thứ tự dòng của `reviews`."""
    day = pd.to_datetime(reviews["timestamp"]).dt.normalize().reset_index(drop=True)
    w = pd.DataFrame({
        "user": pd.factorize(reviews["user_id"])[0], "product": pd.factorize(reviews["product_id"])[0],
        "day": day, "week": day + pd.to_timedelta(6 - day.dt.dayofweek, unit="D"),
        "rating": reviews["rating"].to_numpy(dtype=float)})
    w["rating_sq"] = w["rating"] ** 2
    w["extreme"] = w["rating"].isin([1, 5]).astype(float)

    out = pd.concat([_asof_week(w, "user", "beh"), _asof_week(w, "product", "prd")], axis=1)
    out["raw_rating"] = w["rating"]
    out["raw_is_1star"] = (w["rating"] == 1).astype(float)
    out["raw_is_5star"] = (w["rating"] == 5).astype(float)

    # Mỗi dòng của `days` là một ngày hoạt động của user, nên "ngày liền trước" không phụ thuộc thứ tự trong ngày
    days = w.groupby(["user", "day"], sort=True).agg(n=("rating", "size"), week=("week", "first")).reset_index()
    by_user = days.groupby("user")
    days["first"], days["prev"] = by_user["day"].transform("min"), by_user["day"].shift()
    weekly_max = days.groupby(["user", "week"])["n"].max().groupby(level=0).cummax().rename("max_per_day")
    d = w[["user", "day", "week"]].merge(days.drop(columns="week"), on=["user", "day"], how="left", validate="m:1")
    out["beh_is_single"] = (out["beh_n_reviews"] == 1).astype(float)
    out["beh_is_first_day"] = (d["day"] == d["first"]).astype(float)
    out["beh_days_since_first"] = (d["day"] - d["first"]).dt.days
    out["beh_days_since_prev"] = (d["day"] - d["prev"]).dt.days
    out["beh_n_same_day"] = d["n"]
    out["beh_max_per_day"] = weekly_max.loc[pd.MultiIndex.from_frame(w[["user", "week"]])].to_numpy()
    out["beh_rating_dev_user"] = w["rating"] - out["beh_mean_rating_others"]
    out["beh_day_of_week"] = day.dt.dayofweek
    out["beh_is_weekend"] = (day.dt.dayofweek >= 5).astype(float)

    out["prd_age_days"] = (day - w.groupby("product")["day"].transform("min")).dt.days
    out["prd_rating_dev"] = w["rating"] - out["prd_mean_rating_others"]
    out["prd_abs_rating_dev"] = out["prd_rating_dev"].abs()
    out = out[list(FEATURES)].astype(np.float32)
    out.insert(0, "review_id", reviews["review_id"].to_numpy())
    return out
