"""Định dạng số kiểu Việt và câu chữ dùng chung."""
from __future__ import annotations

import textwrap

import pandas as pd

LABEL_NOTE = "Nhãn là quyết định của bộ lọc Yelp, không ai xác nhận review nào thật sự giả."


def _vn(s: str) -> str:
    return s.replace(",", "_").replace(".", ",").replace("_", ".").replace("-", "−")


def num(x) -> str:
    """354363 -> 354.363"""
    return "" if pd.isna(x) else _vn(f"{x:,.0f}")


def dec(x, digits: int = 3) -> str:
    """0.2404 -> 0,240"""
    return "" if pd.isna(x) else _vn(f"{x:,.{digits}f}")


def pct(x, digits: int = 1) -> str:
    """0.0958 -> 9,6%"""
    return "" if pd.isna(x) else _vn(f"{100 * x:,.{digits}f}%")


def signed(x, digits: int = 3) -> str:
    """0.0693 -> +0,069"""
    return "" if pd.isna(x) else _vn(f"{x:+,.{digits}f}")


def day(iso: str) -> str:
    """2014-07-20 -> 20/07/2014. Bảng vẫn giữ chuỗi gốc nên sắp xếp đúng thứ tự."""
    y, m, d = str(iso)[:10].split("-")
    return f"{d}/{m}/{y}"


def say(s: str) -> str:
    """Đổi cách gọi trong bảng kết quả sang cách gọi trên giao diện."""
    return s.replace("bị lọc", "bị ẩn")


def wrap(s: str, width: int = 46) -> str:
    """Ngắt nhãn dài giữa các điều kiện "a + b + c"; charts.py tách lại theo dấu |."""
    glued = s.replace(" ", "\xa0").replace("\xa0+\xa0", "\xa0+ ")
    return "|".join(textwrap.wrap(glued, width, break_long_words=False, break_on_hyphens=False)).replace("\xa0", " ")
