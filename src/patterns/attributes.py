"""P3: đổi mỗi review thành một "giỏ" gồm 11 thuộc tính rời rạc, để khai phá tập phổ biến và luật kết hợp.

Mỗi thuộc tính nhận đúng một giá trị, nên mỗi review có đúng 11 mục (item) dạng `<thuộc tính>=<giá trị>`.
Ngưỡng cắt là số tròn, chọn theo phân phối của Train mà KHÔNG nhìn nhãn, và cố định trong code nên không cần fit.
Số đo gốc lấy từ `behavior_features` (chỉ nhìn dữ liệu tới hết tuần của review) và từ chính văn bản của review.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.behavior.behavior_features import behavior_features

INF = np.inf
# thuộc tính -> (cột số đo, các mốc cắt: khoảng (a, b], tên từng khoảng, tên khi thiếu số đo)
BINS: dict[str, tuple[str, list[float], list[str], str | None]] = {
    "số sao": ("raw_rating", [0, 1, 2, 3, 4, 5], ["1", "2", "3", "4", "5"], None),
    "user có": ("beh_n_reviews", [0, 1, 2, 9, INF], ["1 review", "2 review", "3-9 review", "từ 10 review"], None),
    "tuổi user": ("beh_days_since_first", [-1, 0, 30, 365, INF],
                  ["ngày đầu", "1-30 ngày", "31-365 ngày", "trên 1 năm"], None),
    "user viết trong ngày": ("beh_n_same_day", [0, 1, INF], ["1 review", "từ 2 review"], None),
    "review khác của user": ("beh_pct_extreme_others", [-1, 1 / 3, 2 / 3, 1],
                             ["ít cực đoan", "cực đoan vừa", "hầu hết 1 hoặc 5 sao"], "chưa có"),
    "nhà hàng có": ("prd_n_reviews", [0, 50, 250, 1000, INF],
                    ["tới 50 review", "51-250 review", "251-1000 review", "trên 1000 review"], None),
    "tuổi nhà hàng": ("prd_age_days", [-1, 180, 730, INF], ["tới 6 tháng", "6 tháng-2 năm", "trên 2 năm"], None),
    "so với TB nhà hàng": ("prd_rating_dev", [-INF, -1.5, -0.5, 0.5, INF],
                           ["thấp hơn trên 1,5 sao", "thấp hơn 0,5-1,5 sao", "lệch dưới 0,5 sao", "cao hơn trên 0,5 sao"],
                           "chưa có để so"),
    "độ dài": ("n_words", [-1, 25, 50, 100, 200, INF],
               ["tới 25 từ", "26-50 từ", "51-100 từ", "101-200 từ", "trên 200 từ"], None),
    "chấm than": ("n_exclaim", [-1, 0, 2, INF], ["không", "1-2 dấu", "từ 3 dấu"], None),
    "ngày viết": ("beh_is_weekend", [-1, 0, 1], ["trong tuần", "cuối tuần"], None),
}


def review_items(reviews: pd.DataFrame) -> pd.DataFrame:
    """Bảng bool đã one-hot, cùng thứ tự dòng với `reviews`: mỗi cột là một mục, mỗi dòng có đúng len(BINS) ô True."""
    x = behavior_features(reviews)
    text = reviews["text"].fillna("").astype(object)
    x["n_words"] = np.fromiter((len(t.split()) for t in text), dtype=float, count=len(text))
    x["n_exclaim"] = np.fromiter((t.count("!") for t in text), dtype=float, count=len(text))
    out = {}
    for name, (col, edges, labels, missing) in BINS.items():
        v = x[col].to_numpy(dtype=float)
        # float32 làm 1/3 và 2/3 lệch nhau ở chữ số thứ 8, nên làm tròn cả hai phía trước khi so với mốc cắt
        k = np.searchsorted(np.round(edges, 5), np.round(v, 5), side="left") - 1
        nan = np.isnan(v)
        if (nan.any() and missing is None) or ((k < 0) | (k >= len(labels)))[~nan].any():
            raise ValueError(f"thuộc tính {name!r} có giá trị thiếu hoặc nằm ngoài các khoảng")
        for i, label in enumerate(labels):
            out[f"{name}={label}"] = (k == i) & ~nan
        if missing is not None:
            out[f"{name}={missing}"] = nan
    return pd.DataFrame(out)
