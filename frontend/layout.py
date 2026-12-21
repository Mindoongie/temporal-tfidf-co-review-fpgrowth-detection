"""Khuôn chung của trang: câu hỏi, câu trả lời, biểu đồ kèm bảng số, giới hạn."""
from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import streamlit as st


def header(title: str, question: str, answer: str) -> None:
    st.title(title)
    st.markdown(f"**Câu hỏi:** {question}")
    st.info(answer)


def table(df: pd.DataFrame, names: dict[str, str], formats: dict[str, Callable] | None = None, **kwargs) -> None:
    """Chỉ hiện các cột trong `names`. Số giữ nguyên giá trị nên vẫn sắp xếp đúng, chỉ đổi cách in."""
    d = df[list(names)].rename(columns=names).reset_index(drop=True)
    style = d.style.format({names[c]: f for c, f in (formats or {}).items()}, na_rep="")
    st.dataframe(style, hide_index=True, width="stretch", **kwargs)


def chart(spec: dict, df: pd.DataFrame | None = None, names: dict[str, str] | None = None,
          formats: dict[str, Callable] | None = None) -> None:
    """Biểu đồ, kèm bảng số thu gọn bên dưới."""
    st.vega_lite_chart(spec, theme=None, width="stretch")
    if df is not None:
        with st.expander("Xem bảng số"):
            table(df, names, formats)


def limits(*items: str) -> None:
    st.header("Giới hạn")
    st.markdown("\n".join(f"- {i}" for i in items))


def choose(label: str, options: list[str], key: str, default: str | None = None) -> str:
    """Nút chọn một; bấm lại vào lựa chọn hiện tại không làm mất lựa chọn."""
    return st.segmented_control(label, options, default=default or options[0], required=True, key=key)


def dots(share: float, caption: str, colors: tuple[str, str], names: tuple[str, str]) -> None:
    """Tỷ lệ vẽ thành 100 chấm: `share` tô màu đầu, còn lại màu sau. Chấm và số hiện dần, xem style.css."""
    n = round(100 * share)
    grid = "".join(f'<i style="--i:{i};background:{colors[i >= n]}"></i>' for i in range(100))
    st.html(f'<figure class="dots" role="img" aria-label="{n}%: {caption}. Trong 100 chấm có {n} {names[0]}, {100 - n} {names[1]}.">'
            f'<div class="n" style="--to:{n}"></div><figcaption>{caption}</figcaption><div class="grid">{grid}</div></figure>')


def legend(colors: tuple[str, ...], names: tuple[str, ...]) -> None:
    st.html('<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{n}</span>' for c, n in zip(colors, names)) + "</div>")


def route(pages: list, current) -> None:
    """Nối các trang thành một mạch: cuối trang dẫn về trang trước và sang trang kế."""
    i = [p.url_path for p in pages].index(current.url_path)
    st.divider()
    left, right = st.columns(2)
    if i > 0:
        left.page_link(pages[i - 1], label=f"Trước: {pages[i - 1].title}", icon=":material/arrow_back:")
    if i + 1 < len(pages):
        right.page_link(pages[i + 1], label=f"Tiếp theo: {pages[i + 1].title}", icon=":material/arrow_forward:")
