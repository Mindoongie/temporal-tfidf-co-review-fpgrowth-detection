"""P3: đưa bằng chứng nhóm về cấp review (cột fpg_*). Không dùng nhãn, không dùng văn bản.

Review r = (user u, nhà hàng p) thuộc tuần có mốc T. r được gắn với nhóm G khi phiên bản mới nhất của G có
mined_through <= T chứa u trong thành viên và p trong các nhà hàng chung. Phiên bản khai phá đúng tại T chỉ dùng dữ liệu
<= T nên được phép chấm review của chính tuần đó.

Nhóm chỉ lộ ra từ lần review chung thứ `min_support`, nên các review chung đầu tiên của nhóm có `fpg_has_group = 0`: lúc
đó chưa ai biết được. Review không thuộc nhóm nào thì mọi cột bằng 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.snapshot import make_cutoffs

FEATURES: dict[str, str] = {
    "fpg_has_group": "Review thuộc ít nhất một nhóm đã lộ ra tới hết tuần",
    "fpg_group_count": "Số nhóm chứa review",
    "fpg_max_size": "Số thành viên của nhóm lớn nhất",
    "fpg_max_support": "Số lần cùng review nhiều nhất của một nhóm",
    "fpg_max_n_products": "Số nhà hàng chung nhiều nhất của một nhóm",
}


def group_features(reviews: pd.DataFrame, versions: list[dict], freq: str = "W") -> pd.DataFrame:
    """`review_id` + các cột trong FEATURES, đúng thứ tự dòng của `reviews`."""
    r = reviews[["review_id", "user_id", "product_id"]].reset_index(drop=True)
    ts, cut = pd.to_datetime(reviews["timestamp"]).to_numpy(), make_cutoffs(reviews["timestamp"], freq).values
    r["decision"] = cut[np.searchsorted(cut, ts, side="left")]
    out = pd.DataFrame(0.0, index=r.index, columns=list(FEATURES), dtype=np.float32)
    out.insert(0, "review_id", r["review_id"])
    if not versions:
        return out
    v = pd.DataFrame(versions)
    v["start"] = pd.to_datetime(v["mined_through"], utc=True).dt.tz_localize(None)
    v = v.sort_values(["group_id", "start"])
    v["end"] = v.groupby("group_id")["start"].shift(-1).fillna(pd.Timestamp.max)      # bị phiên bản sau thay thế
    v["fpg_max_size"], v["fpg_max_n_products"] = v["user_ids"].map(len), v["product_ids"].map(len)
    v = v.rename(columns={"support": "fpg_max_support", "user_ids": "user_id", "product_ids": "product_id"})
    v = v.explode("user_id").explode("product_id").dropna(subset=["product_id"])      # phiên bản rút không có nhà hàng
    v = v.astype({"user_id": "string", "product_id": "string"})
    hit = r.reset_index(names="row").astype({"user_id": "string", "product_id": "string"}).merge(
        v, on=["user_id", "product_id"])
    hit = hit[(hit["start"] <= hit["decision"]) & (hit["decision"] < hit["end"])]
    g = hit.groupby("row")
    agg = g[["fpg_max_size", "fpg_max_support", "fpg_max_n_products"]].max()
    agg["fpg_group_count"], agg["fpg_has_group"] = g.size(), 1.0
    out.loc[agg.index, list(FEATURES)] = agg[list(FEATURES)].to_numpy(dtype=np.float32)
    return out
