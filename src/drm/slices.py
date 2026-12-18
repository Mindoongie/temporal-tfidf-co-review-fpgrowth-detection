"""Lát dữ liệu tăng dần quy mô cho thí nghiệm Scalability (TV1 · GĐ3).

Theo `chốt.md` (GĐ3, TV1): lát cắt tăng dần "từ YelpChi lên YelpNYC ~359k". Nhóm đã chốt hai bộ:

    yelpzip   bộ chính 67k (cỡ YelpChi; scripts/make_sub_from_zip.py + scripts/ingest_raw.py)
    yelpnyc   các nhà hàng YelpNYC lấy từ YelpZip (354,363 review, 914/923 nhà hàng)

`yelpnyc` là bộ interim ĐẦY ĐỦ (có nhãn, văn bản, cùng schema REVIEWS và cùng kiểu `review_id` với bộ 67k), nên chạy
được cả pipeline lẫn các script đo tài nguyên của TV2/TV4. Nhà hàng YelpNYC được nhận ra bằng hàm ghép dấu vân tay
của TV2 (`scripts/tv2_stage3_scale.py::nyc_products`); lát lấy TRỌN review của các nhà hàng đó, nên mật độ đồng
đánh giá là mật độ thật. Hai bộ không giao nhau: bộ 67k được cắt từ phần YelpZip không dính YelpNYC.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .io import write_table
from .schema import REVIEWS, assert_valid
from .snapshot import assert_date_only, build_snapshots

SLICE_ORDER = ["yelpzip", "yelpnyc"]


def nyc_slice(full: pd.DataFrame, nyc_product_ids) -> pd.DataFrame:
    """Toàn bộ review của các nhà hàng YelpNYC trong YelpZip đầy đủ (đã chuẩn hóa REVIEWS)."""
    out = full[full["product_id"].isin(set(nyc_product_ids))]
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
