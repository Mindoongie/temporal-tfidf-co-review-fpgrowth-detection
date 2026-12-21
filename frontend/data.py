"""Nơi duy nhất của giao diện đọc file. Chỉ đọc bảng tổng hợp đã commit trong results/, không tính lại kết quả."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "results"

MODELS = ["M1", "M2", "M3", "M4", "M5"]
MAIN_MODEL = "M2"
USERS = ["1 review", "2 review", "3-9 review", "từ 10 review"]
SIMILARITY = ["dưới 0,5", "0,5-0,7", "0,7-0,9", "0,9-1", "trùng hẳn", "quá ngắn để so"]
LENGTHS = ["tới 10 từ", "11-25 từ", "26-50 từ", "trên 50 từ"]

VAL, TEST, OTHER = "Validation NYC", "Test NYC", "Ngoài NYC"
SETS = {VAL: "models", TEST: "test", OTHER: "other_region"}         # tập -> tiền tố của file
WHOLE_REGION = "toàn bộ vùng"

# Cỡ và ranh giới các tập đã khóa ở docs/data.md, không có trong results/
SPLITS = pd.DataFrame([
    ("Train", "20/10/2004 – 29/12/2013", 247_270, "Học"),
    (VAL, "30/12/2013 – 20/07/2014", 54_786, "Chọn mô hình và ngưỡng"),
    (TEST, "21/07/2014 – 07/01/2015", 52_307, "Kết quả chính, chấm một lần"),
    (OTHER, "Cả giai đoạn", 254_095, "Kiểm tra thêm, chấm một lần"),
], columns=["Tập", "Thời gian", "Số review", "Dùng để"])
N_REVIEWS, N_RESTAURANTS = 354_363, 914


@st.cache_data(show_spinner=False)
def load(name: str) -> pd.DataFrame:
    """Một bảng trong results/, tên không kèm .csv."""
    return pd.read_csv(RESULTS / f"{name}.csv")


def _region(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["subset"] == WHOLE_REGION] if "subset" in df else df


def comparison() -> pd.DataFrame:
    """AP, AUC và mức chênh so với bậc trước của M1–M5 trên cả ba tập, cùng một dạng cột."""
    keep = ["set", "algorithm", "model", "ap", "ap_lo", "ap_hi", "auc", "dap", "dap_lo", "dap_hi", "filter_rate"]
    parts = [_region(load(f"{prefix}_comparison")).assign(set=name) for name, prefix in SETS.items()]
    d = pd.concat(parts, ignore_index=True)
    return d.loc[d["model"].isin(MODELS), keep].reset_index(drop=True)


def operating_points() -> pd.DataFrame:
    """Precision trong k review đầu bảng và ở ngưỡng đã chốt. Ba file đặt tên cột khác nhau."""
    names = {"precision_at_best_threshold": "precision", "precision_binary": "precision",
             "recall_at_best_threshold": "recall", "recall_binary": "recall"}
    parts = [_region(load(f"{prefix}_operating_point")).rename(columns=names).assign(set=name)
             for name, prefix in SETS.items()]
    d = pd.concat(parts, ignore_index=True).merge(comparison()[["set", "algorithm", "model", "filter_rate"]],
                                                  on=["set", "algorithm", "model"], validate="1:1")
    # Bảng Validation không ghi tỷ lệ gắn cờ: số gắn cờ = số bắt được / precision
    d["flagged"] = d["flagged"].fillna(d["recall"] * d["filter_rate"] / d["precision"])
    return d[["set", "algorithm", "model", "filter_rate", "flagged", "precision", "recall",
              "precision@500", "precision@1000", "precision@5000"]]


def segments() -> pd.DataFrame:
    """AP, AUC của LightGBM theo số review user đã viết, trên cả ba tập."""
    other = load("other_region_segments")
    other = other[other["by"] == "số review của user"].rename(columns={"group": "user"})
    parts = [load("models_segments").assign(set=VAL), load("test_segments").assign(set=TEST), other.assign(set=OTHER)]
    return pd.concat(parts, ignore_index=True)[["set", "user", "model", "n_reviews", "filter_rate", "ap", "auc"]]


def pick(df: pd.DataFrame, **where) -> pd.Series:
    """Đúng một dòng khớp điều kiện; không khớp hoặc khớp nhiều dòng thì báo lỗi thay vì hiện số sai."""
    for col, value in where.items():
        df = df[df[col] == value]
    if len(df) != 1:
        raise LookupError(f"{where}: cần đúng một dòng, có {len(df)}")
    return df.iloc[0]


def recovery(phase: str) -> pd.DataFrame:
    """Tổng số nhóm giả lập tìm lại được và số đợt khách hợp lệ bị báo nhầm, cộng qua các seed."""
    d = load("graph_recovery_by_seed")
    cols = ["n_gt", "n_matched", "n_candidates", "control_matched", "control_n"]
    return d[d["phase"] == phase].groupby("method", as_index=False)[cols].sum()


def alerts() -> pd.DataFrame:
    """Mỗi dòng một cảnh báo của P5 trên dữ liệu gốc (bảng gốc ghi mỗi dòng một nhà hàng)."""
    d = load("graph_recovery_restaurant_alerts").astype({"product_id": str})
    key = ["snapshot_id", "size", "n_products", "density", "recurring"]
    return d.groupby(key, as_index=False)["product_id"].agg(", ".join)
