"""Cửa vào dữ liệu chung cho P1–P5: bảng review (không nhãn) kèm tập và tuần, nhãn lấy riêng.

    from src.data.dataset import load_labels, load_reviews
    r = load_reviews("yelpnyc_dev")      # viết code, thử nhanh (chỉ có Train + Validation)
    r = load_reviews()                   # bộ chính, đủ 3 tập, có cột split và snapshot_id, KHÔNG có nhãn
    y = load_labels()                    # review_id, split, label của Train + Validation
    save_features(df, "text")            # -> data/interim/yelpnyc/feat_text.parquet, tự kiểm quy ước
    X = load_features()                  # bước 5: ghép 5 nhánh theo review_id, chỉ Train + Validation

Đặc trưng vẫn phải tính cho cả review thuộc Test (không cần nhãn). Nhãn Test chỉ mở ở bước 6.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT
from .io import read_table
from .leakcheck import check_feature_table
from .schema import FEATURE_PREFIXES, REVIEWS, SchemaError, assert_valid, coerce
from .snapshot import LABEL_COLS, LeakageError

INTERIM = PROJECT_ROOT / "data" / "interim"


def _attach_split(d: Path, reviews: pd.DataFrame) -> pd.DataFrame:
    split = read_table(d, "split")
    out = reviews.merge(split, on="review_id", how="left", validate="one_to_one")
    if len(split) != len(reviews) or out["split"].isna().any():
        raise ValueError(f"{d}: split.parquet không khớp reviews.parquet, chạy lại scripts/make_split.py")
    return out


def load_reviews(name: str = "yelpnyc", root: str | Path | None = None) -> pd.DataFrame:
    """Review kèm `split`, `snapshot_id`, sắp theo (timestamp, review_id). Không có cột nhãn."""
    d = Path(root or INTERIM) / name
    schema = replace(REVIEWS, name="unlabeled_reviews",
                     columns=tuple(c for c in REVIEWS.columns if c.name not in LABEL_COLS))
    path = d / "reviews.parquet"
    raw = (pd.read_parquet(path, columns=schema.column_names) if path.exists()
           else pd.read_csv(d / "reviews.csv", usecols=schema.column_names))
    reviews = coerce(raw, schema)
    assert_valid(reviews, schema)
    return _attach_split(d, reviews)


def load_labels(name: str = "yelpnyc", splits: tuple[str, ...] = ("train", "val"),
                root: str | Path | None = None, final_test: bool = False) -> pd.DataFrame:
    """Nhãn (1 = bị bộ lọc Yelp ẩn). Xin nhãn Test mà không đặt `final_test=True` thì báo lỗi."""
    if "test" in splits and not final_test:
        raise LeakageError("Nhãn Test chỉ được mở ở bước 6 (final_test=True).")
    d = Path(root or INTERIM) / name
    path = d / "reviews.parquet"
    # Kiểm tra toàn bộ khóa trước, rồi chỉ yêu cầu nhãn của tập được phép.
    ids = (pd.read_parquet(path, columns=["review_id"]) if path.exists()
           else pd.read_csv(d / "reviews.csv", usecols=["review_id"], dtype="string"))
    index = _attach_split(d, ids.astype("string"))
    keep = index["split"].isin(splits)
    selected = index.loc[keep, ["review_id", "split"]]
    if selected.empty:
        return selected.reset_index(drop=True).assign(label=pd.Series(dtype="Int8"))
    cols = ["review_id", "label"]
    if path.exists():
        labels = pd.read_parquet(path, engine="pyarrow", columns=cols,
                                 filters=[("review_id", "in", selected.review_id.tolist())])
    else:
        labels = pd.read_csv(d / "reviews.csv", usecols=cols, dtype={"review_id": "string"},
                             skiprows=(index.index[~keep] + 1).tolist())
    out = selected.merge(labels, on="review_id", how="left", validate="one_to_one")
    if not out["label"].isin([0, 1]).all():
        raise SchemaError("Thiếu nhãn hoặc nhãn ngoài {0,1} trong tập được chọn")
    return out.astype({"label": "Int8"})


def load_features(name: str = "yelpnyc", branches: tuple[str, ...] = tuple(FEATURE_PREFIXES),
                  splits: tuple[str, ...] = ("train", "val"), root: str | Path | None = None) -> pd.DataFrame:
    """Ghép `feat_<nhánh>.parquet` theo `review_id`: review_id, split + mọi cột đặc trưng (float32), không có nhãn.

    Thứ tự dòng giống `load_labels` cùng `splits`. File nào thiếu, thừa hoặc trùng review thì báo lỗi, không ghép ngầm.
    """
    d = Path(root or INTERIM) / name
    path = d / "reviews.parquet"
    ids = (pd.read_parquet(path, columns=["review_id"]) if path.exists()
           else pd.read_csv(d / "reviews.csv", usecols=["review_id"], dtype="string"))
    index = _attach_split(d, ids.astype("string"))
    keep = index.loc[index["split"].isin(splits), ["review_id", "split"]].reset_index(drop=True)
    parts = [keep]
    for b in branches:
        f = d / f"feat_{b}.parquet"
        if not f.exists():
            raise FileNotFoundError(f"{f}: chưa có, chạy bước 3 của nhánh này trước (xem README)")
        t = pd.read_parquet(f)
        key = pd.Index(t.pop("review_id").astype("string"))
        if not key.is_unique or len(key) != len(index) or not key.isin(index["review_id"]).all():
            raise SchemaError(f"[feat_{b}] không khớp reviews.parquet của {name}, chạy lại bước 3 của nhánh này")
        bad = [c for c in t if not c.startswith(FEATURE_PREFIXES[b])]
        if bad:
            raise SchemaError(f"[feat_{b}] cột sai tiền tố {bad[:5]}")
        rows = key.get_indexer(keep["review_id"])
        parts.append(t.astype("float32").iloc[rows].reset_index(drop=True))
    return pd.concat(parts, axis=1)


def save_features(df: pd.DataFrame, branch: str, name: str = "yelpnyc", root: str | Path | None = None) -> Path:
    """Kiểm quy ước rồi ghi `feat_<branch>.parquet` cạnh reviews.parquet của bộ `name`; sai thì báo lỗi, không ghi.

    df: `review_id` + các cột số có tiền tố của nhánh (schema.FEATURE_PREFIXES), đủ mọi review của bộ, mỗi review
    một dòng. Không có giá trị thì để NaN, không bỏ dòng. File được ghi theo đúng thứ tự của reviews.parquet.
    """
    if branch not in FEATURE_PREFIXES:
        raise SchemaError(f"nhánh {branch!r} không có, chọn một trong {list(FEATURE_PREFIXES)}")
    d, table = Path(root or INTERIM) / name, f"feat_{branch}"
    reviews = pd.read_parquet(d / "reviews.parquet", columns=["review_id", "timestamp"])
    check_feature_table(df, reviews, table, require_all=True)
    cols = [c for c in df.columns if c != "review_id"]
    if not cols:
        raise SchemaError(f"[{table}] không có cột đặc trưng nào")
    if df.columns.duplicated().any():
        raise SchemaError(f"[{table}] trùng tên cột {sorted(set(df.columns[df.columns.duplicated()]))[:5]}")
    bad = [c for c in cols if not c.startswith(FEATURE_PREFIXES[branch])]
    if bad:
        raise SchemaError(f"[{table}] cột sai tiền tố {bad[:5]}; nhánh này dùng {FEATURE_PREFIXES[branch]}")
    inf = [c for c in cols if np.isinf(df[c].to_numpy(dtype=float, na_value=np.nan)).any()]
    if inf:
        raise SchemaError(f"[{table}] cột có giá trị vô cùng {inf[:5]}; thay bằng NaN")
    out = df.set_index("review_id").loc[reviews["review_id"]].reset_index()
    path = d / f"{table}.parquet"
    out.to_parquet(path, index=False)
    print(f"ghi {path}: {len(out):,} review, {len(cols)} đặc trưng")
    return path
