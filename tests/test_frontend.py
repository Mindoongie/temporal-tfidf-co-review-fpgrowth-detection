"""Giao diện: mọi trang mở được, số trên trang khớp results/, câu chữ đúng quy tắc, không đụng tới Test."""
import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from frontend import charts, data, text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "frontend").rglob("*.py"))
VIEWS = ["models", "behavior", "text", "patterns", "anomaly", "graph"]


def open_view(name: str) -> AppTest:
    return AppTest.from_string(f"from frontend.views.{name} import render\nrender()", default_timeout=60).run()


def words(app: AppTest) -> str:
    assert not app.exception, [e.message for e in app.exception]
    return "\n".join(str(e.value) for kind in (app.title, app.markdown, app.info, app.warning, app.metric, app.caption) for e in kind)


def test_main_opens_on_overview():
    app = AppTest.from_file(str(ROOT / "frontend" / "main.py"), default_timeout=60).run()
    shown = words(app)
    assert "0,251" in shown                                   # AP của M2 trên Test NYC
    hero = " ".join(str(h.value if hasattr(h, "value") else h.proto.body) for h in app.get("html"))
    assert "46%: khi lấy 500 review" in hero and hero.count("--i:") == 200        # hai hình 100 chấm
    assert "59/64" in shown and "14/16" in shown
    assert text.LABEL_NOTE in shown


@pytest.mark.parametrize("view, expected", [
    ("models", ["0,240", "0,251", "17,3%", "0,513", "0,148", "77,1%"]), ("behavior", ["0,188", "0,594", "91,2%"]),
    ("text", ["0,240", "71,7%", "332"]), ("patterns", ["47,5%", "30,3%", "810/932"]),
    ("anomaly", ["13,35%", "9,44%", "64,9%", "5,6%"]), ("graph", ["59/64", "3/64", "4/16", "14/16", "81,4%"])])
def test_view_shows_reported_numbers(view, expected):
    shown = words(open_view(view))
    assert [n for n in expected if n not in shown] == []


@pytest.mark.parametrize("view, key, options", [
    ("models", "algorithm", ["Logistic Regression"]),
    ("models", "contribution", ["Bỏ từng nhánh khỏi M5", "P1 + từng nhánh", "P1+P2 + từng nhánh"]),
    ("models", "filtering", [data.VAL, data.OTHER]), ("models", "segment_metric", ["AUC"]), ("anomaly", "burst_window", ["30 ngày"]),
    ("graph", "graph_control", ["Cùng chấm 5 sao"]), ("graph", "graph_scenario", ["Cùng chấm 5 sao, kéo dài"])])
def test_every_choice_works(view, key, options):
    app = open_view(view)
    for option in options:
        words(app.segmented_control(key=key).set_value(option).run())


def test_rule_filter_can_be_empty():
    app = open_view("patterns")
    assert "Không có luật nào khớp" in words(app.pills(key="rule_length").set_value([]).run())


def test_three_sets_share_one_shape():
    d = data.comparison()
    assert len(d) == 3 * 2 * 5 and d[["ap", "auc", "filter_rate"]].notna().all().all()
    p = data.operating_points()
    assert len(p) == 30 and p.notna().all().all()
    test = p[p["set"] == data.TEST]                            # công thức suy tỷ lệ gắn cờ phải khớp số đã ghi trong bảng Test
    assert (test["recall"] * test["filter_rate"] / test["precision"] - test["flagged"]).abs().max() < 1e-3


def test_pick_refuses_ambiguous_row():
    with pytest.raises(LookupError):
        data.pick(data.comparison(), model="M2")


def test_vietnamese_numbers():
    assert (text.num(354363), text.dec(0.2404), text.pct(0.0958), text.signed(-0.0014, 4)) == ("354.363", "0,240", "9,6%", "−0,0014")


def test_stylesheet_survives_sanitizer():
    assert "<" not in (ROOT / "frontend" / "style.css").read_text(encoding="utf-8")


def test_labels_break_between_conditions():
    s = "số sao: 1 + user có: 1 review + độ dài: 51-100 từ"
    lines = text.wrap(s).split("|")
    assert len(lines) == 2 and " ".join(x.strip() for x in lines) == s and lines[1] == "độ dài: 51-100 từ"
    assert text.day("2014-07-20") == "20/07/2014"


@pytest.mark.parametrize("filled", [True, False])
def test_interval_dots_are_visible_and_axis_is_kept(filled):
    d = data.load("behavior_segments")
    spec = charts.intervals(d, "user", "auc", "auc_lo", "auc_hi", charts.MODEL, tips={}, domain=(0.45, 1.05), filled=filled,
                            ref=(0.5, "mốc"), label="user")
    marks = [m for layer in spec["layer"] for m in layer.get("layer", [layer])]
    dots = [m["mark"] for m in marks if m["mark"]["type"] == "point"]
    assert len(dots) == 1 and dots[0].get("fill", "theo màu") is not None        # fill = None làm chấm biến mất
    scales = [m["encoding"]["x"].get("scale", {}).get("domain") for m in marks]
    assert scales == [[0.45, 1.05]] * len(scales)                                # một lớp thiếu miền là trục quay về 0


def test_wording_and_sources():
    code = {f: f.read_text(encoding="utf-8") for f in SOURCES}
    banned = re.compile(r"review giả(?!i)|spam|gian lận|YelpChi", re.IGNORECASE)
    assert [f.name for f, s in code.items() if banned.search(s)] == []
    # Chỉ đọc bảng tổng hợp: không mở dữ liệu, không gọi script chấm Test
    touches = re.compile(r"interim|yelpzip_other|final_test|evaluate_test|evaluate_other_region|load_labels|read_parquet")
    assert [f.name for f, s in code.items() if touches.search(s)] == []
