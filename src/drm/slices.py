"""Lát dữ liệu tăng dần quy mô cho thí nghiệm Scalability (TV1 · GĐ3).

Mỗi lát là một bộ dữ liệu interim ĐẦY ĐỦ (có nhãn và văn bản, cùng schema REVIEWS, cùng `review_id` gốc của
YelpZip) nên chạy được cả pipeline B0–B3 lẫn các script đo tài nguyên của TV2/TV4:

    yelpzip         bộ 67k của nhóm (scripts/make_sub_from_zip.py, đã có trong data/interim/yelpzip)
    yelpzip_nonnyc  YelpZip bỏ các nhà hàng thuộc YelpNYC
    yelpnyc         các nhà hàng của YelpNYC trong YelpZip (~359k review như kế hoạch)
    yelpzip_full    toàn bộ YelpZip

Cách nhận ra nhà hàng YelpNYC dùng lại hàm ghép dấu vân tay của TV2 (`scripts/tv2_stage3_scale.py::nyc_products`),
để lát của TV1 và số liệu của TV2 khớp nhau. Mỗi lát lấy TRỌN review của các nhà hàng được chọn nên mật độ đồng
đánh giá là mật độ thật của bộ đó (không lấy mẫu ngẫu nhiên review).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .io import write_table
from .schema import REVIEWS, assert_valid
from .snapshot import assert_date_only, build_snapshots

SLICE_ORDER = ["yelpzip", "yelpzip_nonnyc", "yelpnyc", "yelpzip_full"]


def build_slices(full: pd.DataFrame, nyc_product_ids) -> dict[str, pd.DataFrame]:
    """Từ YelpZip đầy đủ (đã chuẩn hóa REVIEWS) tạo các lát lớn; bộ 67k không tạo lại ở đây."""
    nyc = full["product_id"].isin(set(nyc_product_ids))
    out = {"yelpzip_nonnyc": full[~nyc], "yelpnyc": full[nyc], "yelpzip_full": full}
    return {k: v.sort_values(["timestamp", "review_id"], kind="mergesort").reset_index(drop=True)
            for k, v in out.items()}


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
