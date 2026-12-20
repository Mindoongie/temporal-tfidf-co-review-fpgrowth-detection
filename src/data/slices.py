"""Tách bộ YelpNYC từ YelpZip đầy đủ và thống kê/băm để đối chiếu giữa các máy.

`yelpnyc`: 354,363 review của 914/923 nhà hàng YelpNYC, lấy TRỌN review của từng nhà hàng. Nhà hàng được nhận ra bằng
dấu vân tay (ngày, số sao), xem `scripts/make_yelpnyc.py::nyc_products`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .io import write_table
from .schema import REVIEWS, assert_valid
from .snapshot import assert_date_only, build_snapshots


def nyc_slice(full: pd.DataFrame, nyc_product_ids) -> pd.DataFrame:
    """Toàn bộ review của các nhà hàng YelpNYC trong YelpZip đầy đủ (đã chuẩn hóa REVIEWS)."""
    out = full[full["product_id"].isin(set(nyc_product_ids))]
    return out.sort_values(["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)


def other_slice(full: pd.DataFrame, nyc_product_ids) -> pd.DataFrame:
    """Phần YelpZip ngoài YelpNYC, để dành cho bước 6. 9 nhà hàng YelpNYC không ghép được không có mặt trong YelpZip
    (mức trùng với mọi nhà hàng còn lại chỉ ở mức ngẫu nhiên), nên không phải loại thêm nhà hàng nào."""
    out = full[~full["product_id"].isin(set(nyc_product_ids))]
    return out.sort_values(["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)


def id_digest(review_ids: pd.Series) -> str:
    """Băm tập review_id (không phụ thuộc thứ tự) để đối chiếu lát giữa các máy."""
    h = hashlib.sha1()
    for rid in sorted(review_ids.astype(str)):
        h.update(rid.encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


def slice_stats(df: pd.DataFrame) -> dict:
    ts = pd.to_datetime(df["timestamp"])
    uc = df["user_id"].value_counts()
    return {"n_reviews": int(len(df)), "n_users": int(df["user_id"].nunique()),
            "n_products": int(df["product_id"].nunique()),
            "start": str(ts.min().date()), "end": str(ts.max().date()),
            "filtered_rate": float(df["label"].mean()),
            "reviews_per_user": float(uc.mean()),
            "pct_reviews_by_users_ge3": float(uc[uc >= 3].sum() / len(df)),
            "reviews_per_product": float(len(df) / df["product_id"].nunique()),
            "review_id_sha": id_digest(df["review_id"])}


def write_slice(df: pd.DataFrame, interim_root: Path, name: str, freq: str = "W", fmt: str = "parquet") -> Path:
    """Ghi lát theo đúng bố cục interim của pipeline: <interim_root>/<name>/{reviews,snapshots}."""
    assert_valid(df, REVIEWS)
    assert_date_only(df["timestamp"])
    out = Path(interim_root) / name
    write_table(df, out, "reviews", fmt)
    write_table(build_snapshots(df, freq), out, "snapshots", fmt)
    return out
