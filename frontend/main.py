"""Khung ứng dụng và menu. Chạy từ gốc repo: `streamlit run frontend/main.py`."""
import sys
from pathlib import Path

import streamlit as st

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:                       # Streamlit chỉ thêm frontend/, không thêm gốc repo
    sys.path.insert(0, ROOT)

from frontend import layout, text  # noqa: E402
from frontend.views import anomaly, behavior, graph, models, overview, patterns, text as text_view  # noqa: E402

st.set_page_config(page_title="Review bị bộ lọc Yelp ẩn", page_icon=":material/visibility_off:", layout="wide")
st.html(Path(__file__).with_name("style.css"))

pages = {
    "models": st.Page(models.render, title="Kết quả mô hình", icon=":material/leaderboard:", url_path="ket-qua"),
    "P1": st.Page(behavior.render, title="P1. Hành vi", icon=":material/person:", url_path="hanh-vi"),
    "P2": st.Page(text_view.render, title="P2. Văn bản", icon=":material/notes:", url_path="van-ban"),
    "P3": st.Page(patterns.render, title="P3. Luật và nhóm", icon=":material/rule:", url_path="luat-va-nhom"),
    "P4": st.Page(anomaly.render, title="P4. Đột biến", icon=":material/monitoring:", url_path="dot-bien"),
    "P5": st.Page(graph.render, title="P5. Quan hệ", icon=":material/hub:", url_path="quan-he"),
}
home = st.Page(lambda: overview.render(pages), title="Tổng quan", icon=":material/home:", url_path="tong-quan", default=True)

route = [home, *(pages[p] for p in ("P1", "P2", "P3", "P4", "P5")), pages["models"]]      # cũng là thứ tự trình bày
page = st.navigation({"": route[:1], "Năm góc khai phá": route[1:6], "Ghép lại": route[6:]})
page.run()
layout.route(route, page)
st.caption(text.LABEL_NOTE)
