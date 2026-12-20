"""Kiểm tra rò rỉ tự động cho mọi bảng đặc trưng trước khi đưa vào mô hình.

Ba lớp kiểm tra, từ rẻ đến đắt:

1. Kiểm tra CẤU TRÚC (`check_feature_table`): khóa review_id hợp lệ và duy nhất, không có cột nhãn,
   không có cột định danh/thời gian lọt vào làm đặc trưng, và nếu bảng khai báo mốc quyết định
   (`decision_time` / `snapshot_cutoff`) thì mốc đó phải >= thời điểm review và <= cutoff.
2. Kiểm tra NHÓM (`check_group_versions`): mỗi phiên bản nhóm khai báo `mined_through`; mọi thành viên
   phải có review trên mọi sản phẩm hỗ trợ ở thời điểm <= mined_through (nhóm không thể "biết trước").
3. Kiểm tra HÀNH VI (`check_future_invariance`, `check_label_invariance`): chạy lại hàm đặc trưng trên dữ liệu
   bị CẮT CỤT tại mốc c (hoặc bị xáo nhãn). Đặc trưng của review có timestamp <= c phải giữ nguyên.
   Đây là phép thử mạnh nhất: bắt được cả rò rỉ "ngầm" (ví dụ thống kê toàn cục fit trên cả tương lai)
   mà kiểm tra cấu trúc không thấy.
   `check_order_invariance` bắt một đường rò rỉ riêng của bộ dữ liệu này: trong file nguồn, review bị lọc của mỗi
   nhà hàng đứng TRƯỚC review hiển thị, nên `review_id` và thứ tự dòng chứa sẵn nhãn (xem docs/data.md).
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .schema import FORBIDDEN_FEATURE_COLUMNS
from .snapshot import LeakageError

# Cột chỉ để truy vết, không được dùng làm đặc trưng mô hình
TRACE_COLUMNS = {"review_id", "user_id", "product_id", "timestamp", "decision_time",
                 "snapshot_cutoff", "snapshot_id", "split", "text", "dataset", "group_id"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Các cột được phép đưa vào mô hình (bỏ cột truy vết)."""
    return [c for c in df.columns if c not in TRACE_COLUMNS and c not in FORBIDDEN_FEATURE_COLUMNS]


def check_feature_table(feats: pd.DataFrame, reviews: pd.DataFrame, name: str = "features",
                        cutoff=None, require_all: bool = False) -> dict:
    """Kiểm tra cấu trúc một bảng đặc trưng cấp review. Trả về tóm tắt; lỗi thì raise LeakageError."""
    errs: list[str] = []
    if "review_id" not in feats.columns:
        raise LeakageError(f"[{name}] thiếu cột review_id")
    leak = FORBIDDEN_FEATURE_COLUMNS & set(feats.columns)
    if leak:
        errs.append(f"có cột nhãn {sorted(leak)}")
    dup = int(feats["review_id"].duplicated().sum())
    if dup:
        errs.append(f"{dup} review_id bị lặp")
    known = feats["review_id"].isin(reviews["review_id"])
    if not known.all():
        errs.append(f"{int((~known).sum())} review_id không có trong bảng reviews")
    ts = feats[["review_id"]].merge(reviews[["review_id", "timestamp"]], on="review_id", how="left")["timestamp"]
    ts = pd.to_datetime(ts).dt.normalize().values
    if "decision_time" in feats.columns:
        dt = _to_naive(feats["decision_time"]).dt.normalize().values
        bad = dt < ts
        if bad.any():
            errs.append(f"{int(bad.sum())} dòng có decision_time trước thời điểm review")
    if "snapshot_cutoff" in feats.columns:
        sc = _to_naive(feats["snapshot_cutoff"]).values
        bad = sc < ts
        if bad.any():
            errs.append(f"{int(bad.sum())} dòng có snapshot_cutoff trước thời điểm review")
    if cutoff is not None:
        bad = ts > np.datetime64(pd.Timestamp(cutoff))
        if bad.any():
            errs.append(f"{int(bad.sum())} review sau cutoff {cutoff} vẫn có đặc trưng")
    if require_all:
        missing = int((~reviews["review_id"].isin(feats["review_id"])).sum())
        if missing:
            errs.append(f"{missing} review không có dòng đặc trưng")
    cols = feature_columns(feats)
    nonnum = [c for c in cols if not pd.api.types.is_numeric_dtype(feats[c])]
    if nonnum:
        errs.append(f"cột đặc trưng không phải số: {nonnum[:5]}")
    if errs:
        raise LeakageError(f"[{name}] " + "; ".join(errs))
    return {"table": name, "rows": int(len(feats)), "n_features": len(cols),
            "nan_share": float(feats[cols].isna().mean().mean()) if cols else 0.0}


def check_group_versions(groups: Iterable[dict], reviews: pd.DataFrame) -> int:
    """groups: các dict {group_id, user_ids, product_ids, mined_through}. Trả về số phiên bản đã kiểm."""
    r = reviews[["user_id", "product_id", "timestamp"]].copy()
    r["timestamp"] = pd.to_datetime(r["timestamp"])
    first = r.groupby(["user_id", "product_id"])["timestamp"].min()
    n = 0
    for g in groups:
        mt = _to_naive(pd.Series([g["mined_through"]])).iloc[0]
        if len(set(g["user_ids"])) < 2:
            raise LeakageError(f"nhóm {g['group_id']} có < 2 thành viên")
        for p in g["product_ids"]:
            for u in g["user_ids"]:
                t = first.get((u, p))
                if t is None or t > mt:
                    raise LeakageError(
                        f"nhóm {g['group_id']} (mined_through={mt.date()}): user {u} chưa review {p} tại mốc khai phá")
        n += 1
    return n


def check_future_invariance(fn: Callable[[pd.DataFrame], pd.DataFrame], reviews: pd.DataFrame,
                            cutoffs: Iterable, name: str = "features", atol: float = 1e-6,
                            full: pd.DataFrame | None = None) -> list[dict]:
    """fn(reviews) -> DataFrame có review_id + cột đặc trưng.

    Với mỗi cutoff c: đặc trưng tính trên dữ liệu đầy đủ và trên dữ liệu cắt cụt tại c phải trùng nhau
    cho mọi review có timestamp <= c. Khác nhau nghĩa là hàm đã đọc dữ liệu tương lai.
    """
    full = fn(reviews) if full is None else full
    full = full.set_index("review_id")
    out = []
    for c in cutoffs:
        c = pd.Timestamp(c)
        trunc_reviews = reviews.loc[pd.to_datetime(reviews["timestamp"]) <= c]
        if trunc_reviews.empty:
            continue
        trunc = fn(trunc_reviews).set_index("review_id")
        ids = trunc.index.intersection(full.index)
        cols = [x for x in feature_columns(trunc.reset_index()) if x in full.columns]
        a = full.loc[ids, cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        b = trunc.loc[ids, cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        diff = ~np.isclose(a, b, atol=atol, equal_nan=True)
        if diff.any():
            r_idx, c_idx = np.nonzero(diff)
            bad_cols = sorted({cols[j] for j in c_idx})
            raise LeakageError(
                f"[{name}] đặc trưng thay đổi khi bỏ dữ liệu sau {c.date()}: "
                f"{len(set(r_idx))} review, cột {bad_cols[:8]}")
        out.append({"table": name, "cutoff": str(c.date()), "reviews_checked": int(len(ids)),
                    "columns_checked": len(cols)})
    return out


def check_label_invariance(fn: Callable[[pd.DataFrame], pd.DataFrame], reviews: pd.DataFrame,
                           name: str = "features", seed: int = 0, full: pd.DataFrame | None = None) -> dict:
    """Xáo trộn/đảo nhãn rồi chạy lại: đặc trưng phải không đổi (không module nào được đọc nhãn)."""
    full = fn(reviews) if full is None else full
    shuffled = reviews.copy()
    if "label" in shuffled.columns:
        rng = np.random.default_rng(seed)
        shuffled["label"] = rng.permutation(shuffled["label"].to_numpy())
    if "label_raw" in shuffled.columns:
        shuffled["label_raw"] = "X"
    other = fn(shuffled)
    a = full.set_index("review_id").sort_index()
    b = other.set_index("review_id").sort_index()
    cols = [x for x in feature_columns(a.reset_index()) if x in b.columns]
    if not np.allclose(a[cols].to_numpy(dtype=float), b[cols].to_numpy(dtype=float), equal_nan=True):
        raise LeakageError(f"[{name}] đặc trưng thay đổi khi đổi nhãn: module đang đọc nhãn")
    return {"table": name, "label_invariant": True, "columns_checked": len(cols)}


def check_order_invariance(fn: Callable[[pd.DataFrame], pd.DataFrame], reviews: pd.DataFrame,
                           name: str = "features", seed: int = 0, atol: float = 1e-6,
                           full: pd.DataFrame | None = None) -> dict:
    """Xáo thứ tự dòng và đánh lại review_id ngẫu nhiên rồi chạy lại: đặc trưng phải không đổi.

    Đổi nghĩa là hàm phá hòa (review cùng ngày) theo review_id hoặc theo thứ tự dòng, mà thứ tự đó chứa nhãn.
    """
    full = fn(reviews) if full is None else full
    rng = np.random.default_rng(seed)
    ids = reviews["review_id"].astype(str).to_numpy()
    new = np.array([f"x{i:09d}" for i in rng.permutation(len(ids))])
    other = reviews.assign(review_id=new).iloc[rng.permutation(len(ids))].reset_index(drop=True)
    b = fn(other).set_index("review_id").loc[new]
    a = full.set_index("review_id").loc[ids]
    cols = feature_columns(a.reset_index())
    diff = ~np.isclose(a[cols].to_numpy(dtype=float), b[cols].to_numpy(dtype=float), atol=atol, equal_nan=True)
    if diff.any():
        raise LeakageError(f"[{name}] đặc trưng đổi khi xáo review_id/thứ tự dòng: {int(diff.any(axis=1).sum())} "
                           f"review, cột {[cols[j] for j in np.flatnonzero(diff.any(axis=0))][:8]}")
    return {"table": name, "order_invariant": True, "columns_checked": len(cols)}


def _to_naive(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s, utc=True, format="mixed")
    return s.dt.tz_convert(None)
