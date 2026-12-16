"""B3 — gộp bằng chứng nhóm về cấp review: thành viên nhóm (fpg_, TV2) và tương đồng nội dung nhóm (gcs_, TV3).

Phần GCS sử dụng module chính thức của TV3 (`text_pipeline.lsh_similarity.compute_official_gcs_features`):
  - Làm sạch văn bản bằng `text_pipeline.preprocess.clean_text` (giữ nguyên dấu phủ định).
  - Tính cả TF-IDF Cosine (fit-free HashingVectorizer chống rò rỉ) lẫn Shingle Jaccard chính xác
    giữa các thành viên KHÁC NHAU trong nhóm trên cùng sản phẩm hỗ trợ.
  - Gắn cờ rõ `gcs_has_group = 0` khi review không có bằng chứng nhóm.

Quy tắc gắn nhóm (giao thức chấm theo lô, docs/snapshot.md): review r = (u, p, t) thuộc lô có mốc cutoff T_k
(thời điểm ra quyết định). r được gắn nhóm G khi phiên bản mới nhất của G có mined_through <= T_k chứa u
trong thành viên và p trong sản phẩm hỗ trợ. Phiên bản khai phá tại đúng T_k chỉ dùng dữ liệu <= T_k nên
được phép chấm chính lô k (khác module TV4 dùng mined_through < t, xem docs/pipeline.md).
Review không gắn nhóm nào: các đặc trưng = 0 và `fpg_has_group = 0`, `gcs_has_group = 0`.
"""
from __future__ import annotations

import bisect
from collections import defaultdict

import numpy as np
import pandas as pd

from text_pipeline.lsh_similarity import (
    OFFICIAL_GCS_COLUMNS as GCS_COLUMNS,
    compute_official_gcs_features,
)

from ..snapshot import make_cutoffs

# Gộp nhóm về cấp review (TV2): count + max + mean của Group Size, Group Support, số sản phẩm của nhóm.
FPG_COLUMNS = ["fpg_has_group", "fpg_group_count",
               "fpg_max_size", "fpg_mean_size", "fpg_max_support", "fpg_mean_support",
               "fpg_max_n_products", "fpg_mean_n_products"]


def _ts(s) -> pd.Timestamp:
    return pd.Timestamp(s).tz_localize(None) if pd.Timestamp(s).tzinfo else pd.Timestamp(s)


def group_features(reviews: pd.DataFrame, versions: list[dict], freq: str = "W") -> pd.DataFrame:
    r = reviews[["review_id", "user_id", "product_id", "timestamp", "text"]].sort_values(
        ["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)
    r["timestamp"] = pd.to_datetime(r["timestamp"])
    out = pd.DataFrame(0.0, index=r.index, columns=FPG_COLUMNS, dtype=np.float32)
    out.insert(0, "review_id", r["review_id"].values)
    if not versions:
        for col in GCS_COLUMNS:
            out[col] = np.float32(0.0)
        return out

    # phiên bản theo group_id, sắp theo mined_through
    by_gid: dict[str, list] = defaultdict(list)
    for v in versions:
        by_gid[v["group_id"]].append((_ts(v["mined_through"]), v))
    for gid in by_gid:
        by_gid[gid].sort(key=lambda x: x[0])
    user_gids: dict[str, set] = defaultdict(set)
    for gid, vs in by_gid.items():
        for _, v in vs:
            for u in v["user_ids"]:
                user_gids[u].add(gid)

    ts = r["timestamp"].values
    cutoffs = make_cutoffs(r["timestamp"], freq)
    decision = cutoffs.values[np.searchsorted(cutoffs.values, ts, side="left")]   # mốc T_k của lô chứa review

    for i in range(len(r)):
        u, p, t = r.at[i, "user_id"], r.at[i, "product_id"], pd.Timestamp(decision[i])
        assigned = []
        for gid in user_gids.get(u, ()):
            vs = by_gid[gid]
            k = bisect.bisect_right([m for m, _ in vs], t) - 1     # mined_through <= T_k
            if k < 0:
                continue
            mt, v = vs[k]
            if p in v["product_ids"]:
                assigned.append((gid, mt, v))
        if not assigned:
            continue
        size = [len(v["user_ids"]) for *_, v in assigned]
        sup = [v["support"] for *_, v in assigned]
        npr = [len(v["product_ids"]) for *_, v in assigned]
        out.loc[i, FPG_COLUMNS] = [1, len(assigned), max(size), float(np.mean(size)), max(sup), float(np.mean(sup)),
                                   max(npr), float(np.mean(npr))]

    # Ghép GCS chính thức của TV3 (tính cùng thứ tự review_id, nhân quả theo mốc lô)
    gcs_df = compute_official_gcs_features(r, versions, freq=freq)
    out = out.merge(gcs_df, on="review_id", how="left", validate="one_to_one")
    return out
