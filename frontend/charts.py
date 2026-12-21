"""Biểu đồ dùng chung. Màu có nghĩa cố định trên mọi trang (docs/ui.md mục 5).

Mỗi hàm trả về đặc tả Vega-Lite dạng dict và được nhớ lại, vì Altair mất vài trăm ms để dựng một biểu đồ.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

HIDDEN, SHOWN, MODEL = "#f47230", "#257de0", "#6a4ce2"      # bị ẩn, hiển thị, kết quả mô hình
MUTED = "#8f8f8f"                                          # mốc so sánh
INK, INK2, GRID, AXIS = "#191919", "#5f5f5f", "#e7e7e7", "#c2c2c2"
HIDDEN_RAMP = ["#fdeee5", "#f9b48f", "#f47230", "#b5440f"]
FONT = '"Source Sans", "Segoe UI", sans-serif'
LINES = "split(datum.label, '|')"                          # nhãn nhiều dòng, xem text.wrap


def finish(chart: alt.TopLevelMixin) -> dict:
    number = alt.NumberLocale(decimal=",", thousands=".", grouping=[3], currency=["", " đ"])
    axis = dict(labelFont=FONT, titleFont=FONT, labelColor=INK2, titleColor=INK2, labelFontSize=13, titleFontSize=13,
                titleFontWeight="normal", labelFlush=False, gridColor=GRID, domainColor=AXIS, tickColor=AXIS, labelLimit=420)
    legend = dict(labelFont=FONT, titleFont=FONT, labelColor=INK, labelFontSize=13, orient="top", title=None,
                  labelLimit=400, symbolStrokeWidth=0)
    return chart.configure(font=FONT, background="#ffffff", locale=alt.Locale(number=number)).configure_axis(
        **axis).configure_legend(**legend).configure_view(stroke=None).to_dict()


def _color(by: str | None, colors: dict[str, str] | str, legend: bool = True):
    if by is None:
        return alt.value(colors)
    return alt.Color(f"{by}:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                     legend=alt.Legend() if legend and len(colors) > 1 else None)


def _tooltip(tips: dict[str, tuple[str, str]]):
    """{cột: (tên hiện, định dạng d3)}; định dạng rỗng là chữ."""
    return [alt.Tooltip(f"{c}:Q", title=t, format=f) if f else alt.Tooltip(f"{c}:N", title=t) for c, (t, f) in tips.items()]


def _reference(value: float, text: str, scale: alt.Scale) -> alt.LayerChart:
    """`scale` phải trùng với các lớp khác, nếu không Vega-Lite gộp thêm miền mặc định (từ 0) vào trục."""
    d = alt.Chart(pd.DataFrame({"v": [value], "t": [text]}))
    x = alt.X("v:Q", scale=scale)
    return (d.mark_rule(color=INK2, strokeDash=[6, 4], strokeWidth=1.5).encode(x=x)
            + d.mark_text(color=INK2, align="left", dx=5, dy=-8, font=FONT, fontSize=12).encode(
                x=x, y=alt.value(0), text="t:N"))


@st.cache_data(show_spinner=False)
def bars(df: pd.DataFrame, y: str, x: str, colors, *, label: str, tips: dict, by: str | None = None, order=None,
         lo: str | None = None, hi: str | None = None, fmt: str = ".0%", title: str = "", x_max: float | None = None,
         ref: tuple[float, str] | None = None, legend: bool = True, ticks: list[float] | None = None) -> dict:
    """Cột ngang; `label` là cột chữ in ở đầu thanh. `by` chia mỗi dòng thành nhiều thanh."""
    n_by = df.groupby(y)[by].nunique().max() if by else 1      # mỗi dòng một thanh thì `by` chỉ để tô màu
    x_max = x_max or df[hi or x].max() * 1.3
    enc = dict(y=alt.Y(f"{y}:N", sort=order, title=None, axis=alt.Axis(labelExpr=LINES, ticks=False, domain=False)))
    if n_by > 1:
        enc["yOffset"] = alt.YOffset(f"{by}:N", sort=list(colors))
    base = alt.Chart(df).encode(**enc)
    scale = alt.Scale(domain=[0, x_max], nice=False)
    size = 18 if n_by == 1 else 14
    layers = [base.mark_bar(size=size, cornerRadiusEnd=4).encode(
        x=alt.X(f"{x}:Q", scale=scale, title=title or None, axis=alt.Axis(format=fmt, **(dict(values=ticks) if ticks else dict(tickCount=5)))),
        color=_color(by, colors, legend), tooltip=_tooltip(tips))]
    if lo:
        layers.append(base.mark_rule(color=INK, strokeWidth=1.2).encode(x=f"{lo}:Q", x2=f"{hi}:Q"))
    layers.append(base.mark_text(align="left", dx=6, color=INK, font=FONT, fontSize=13).encode(
        x=f"{hi or x}:Q", text=f"{label}:N"))
    if ref:
        layers.insert(1, _reference(*ref, scale))
    return finish(alt.layer(*layers).properties(height=alt.Step(28 if n_by == 1 else 20)))


@st.cache_data(show_spinner=False)
def intervals(df: pd.DataFrame, y: str, x: str, lo: str, hi: str, colors, *, tips: dict, by: str | None = None, order=None,
              domain: tuple[float, float] | None = None, fmt: str = ".2f", title: str = "", filled: bool = True,
              ref: tuple[float, str] | None = None, label: str | None = None, y_labels: bool = True,
              legend: bool = True, step: int = 34) -> dict:
    """Chấm kèm khoảng tin cậy 95%."""
    axis = alt.Axis(labelExpr=LINES, ticks=False, domain=False, labels=y_labels)
    base = alt.Chart(df).encode(y=alt.Y(f"{y}:N", sort=order, title=None, axis=axis), color=_color(by, colors, legend))
    scale = alt.Scale(domain=list(domain), nice=False) if domain else alt.Scale(zero=False)
    X = alt.X(f"{x}:Q", scale=scale, title=title or None, axis=alt.Axis(format=fmt, tickCount=5))
    layers = [base.mark_rule(strokeWidth=2).encode(x=alt.X(f"{lo}:Q", scale=scale, title=title or None), x2=f"{hi}:Q"),
              base.mark_point(size=110, filled=filled, strokeWidth=2, opacity=1, **({} if filled else dict(fill="#ffffff"))).encode(
                  x=X, tooltip=_tooltip(tips))]
    if label:
        layers.append(base.mark_text(align="left", dx=8, font=FONT, fontSize=13).encode(
            x=alt.X(f"{hi}:Q", scale=scale), text=f"{label}:N", color=alt.value(INK)))
    if ref:
        layers.insert(0, _reference(*ref, scale))
    return finish(alt.layer(*layers).properties(height=alt.Step(step)))


@st.cache_data(show_spinner=False)
def dumbbell(df: pd.DataFrame, y: str, x: str, by: str, colors: dict[str, str], *, tips: dict, order=None, fmt: str = ".0%",
             title: str = "", domain: tuple[float, float] | None = None, step: int = 40) -> dict:
    """Hai chấm trên một dòng, nối nhau: so cùng một thứ ở hai tập."""
    base = alt.Chart(df).encode(y=alt.Y(f"{y}:N", sort=order, title=None,
                                        axis=alt.Axis(labelExpr=LINES, ticks=False, domain=False)))
    scale = alt.Scale(domain=list(domain), nice=False) if domain else alt.Scale(zero=True)
    line = base.mark_rule(color=AXIS, strokeWidth=2).encode(x=alt.X(f"min({x}):Q", scale=scale), x2=f"max({x}):Q")
    dots = base.mark_circle(size=120, opacity=1).encode(
        x=alt.X(f"{x}:Q", scale=scale, title=title or None, axis=alt.Axis(format=fmt, tickCount=6)),
        color=_color(by, colors), tooltip=_tooltip(tips))
    return finish((line + dots).properties(height=alt.Step(step)))


@st.cache_data(show_spinner=False)
def heatmap(df: pd.DataFrame, x: str, y: str, value: str, *, label: str, tips: dict, x_title: str, y_title: str,
            x_order=None, y_order=None) -> dict:
    """Bảng nhiệt tỷ lệ bị ẩn, số in trong từng ô."""
    top = float(df[value].max())
    base = alt.Chart(df).encode(x=alt.X(f"{x}:N", sort=x_order, title=x_title, axis=alt.Axis(labelAngle=0, ticks=False, domain=False)),
                                y=alt.Y(f"{y}:N", sort=y_order, title=y_title, axis=alt.Axis(ticks=False, domain=False)))
    cells = base.mark_rect(stroke="#ffffff", strokeWidth=2).encode(
        color=alt.Color(f"{value}:Q", scale=alt.Scale(domain=[0, top], range=HIDDEN_RAMP, interpolate="lab"), legend=None),
        tooltip=_tooltip(tips))
    text = base.mark_text(font=FONT, fontSize=15).encode(
        text=f"{label}:N", color=alt.condition(alt.datum[value] > 0.8 * top, alt.value("#ffffff"), alt.value(INK)))
    return finish((cells + text).properties(height=alt.Step(46)))


@st.cache_data(show_spinner=False)
def lines(df: pd.DataFrame, x: str, y: str, by: str, colors: dict[str, str], *, tips: dict, fmt: str = ".0%", title: str = "",
          domain: tuple[float, float] | None = None, height: int = 280) -> dict:
    """Đường theo thời gian."""
    scale = alt.Scale(domain=list(domain), nice=False) if domain else alt.Scale(zero=True)
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:O", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", scale=scale, title=title or None, axis=alt.Axis(format=fmt, tickCount=5)), color=_color(by, colors))
    return finish((base.mark_line(strokeWidth=2) + base.mark_circle(size=70, opacity=1).encode(tooltip=_tooltip(tips)))
                  .properties(height=height))


@st.cache_data(show_spinner=False)
def scatter(df: pd.DataFrame, x: str, y: str, color: str, *, label: str, tips: dict, x_title: str, y_title: str,
            ref: tuple[float, str], fmt: str = ".0%", height: int = 340) -> dict:
    """Mỗi chấm một trường hợp; `label` rỗng thì chỉ hiện khi rê chuột."""
    room = alt.Scale(domain=[0, df[x].max() * 1.15], nice=False)                      # chừa chỗ cho nhãn của chấm ngoài cùng
    base = alt.Chart(df).encode(x=alt.X(f"{x}:Q", title=x_title, scale=room, axis=alt.Axis(tickCount=8)),
                                y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(format=fmt, tickCount=6)))
    line = alt.Chart(pd.DataFrame({"v": [ref[0]], "t": [ref[1]]}))
    rule = line.mark_rule(color=INK2, strokeDash=[6, 4], strokeWidth=1.5).encode(y="v:Q")
    name = line.mark_text(color=INK2, align="right", dy=-8, font=FONT, fontSize=12).encode(
        x=alt.value("width"), y="v:Q", text="t:N")
    dots = base.mark_circle(size=130, color=color, opacity=0.85, stroke="#ffffff", strokeWidth=2).encode(tooltip=_tooltip(tips))
    text = base.mark_text(align="left", dx=10, color=INK, font=FONT, fontSize=13).encode(text=f"{label}:N")
    return finish(alt.layer(rule, name, dots, text).properties(height=height))
