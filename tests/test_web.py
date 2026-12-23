"""Giao diện web: số khớp results/, bảy trang dựng được trong Chrome, chạy không cần mạng, câu chữ đúng quy tắc."""
import os
import re
import shutil
import subprocess
from html import unescape
from pathlib import Path

import pytest

from frontend import build, data

WEB = Path(__file__).resolve().parents[1] / "frontend" / "web"
CODE = [p for p in WEB.rglob("*") if p.suffix in {".js", ".css", ".html"}]
CHROME = next((p for p in [shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chrome"),
                           os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
                           os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe")] if p and Path(p).exists()), None)


def test_data_matches_results():
    assert (WEB / "data.js").read_text(encoding="utf-8") == build.content(), "chạy lại: python frontend/build.py"


@pytest.mark.skipif(CHROME is None, reason="không có Chrome hay Edge")
@pytest.mark.parametrize("page, expected", [
    ("tong-quan", ["106 bị ẩn", "39,4%", "0,251", "46,5%", "59/64", "14/16", "354.363"]), ("hanh-vi", ["0,188", "0,594", "91,2%"]),
    ("van-ban", ["0,240", "71,7%", "332"]), ("luat", ["47,5%", "30,3%", "Trong 932 nhóm, 810 nhóm", "431/443"]),
    ("dot-bien", ["13,35%", "9,44%", "64,9%", "5,6%"]), ("quan-he", ["59/64", "3/64", "4/16", "14/16", "81,4%"]),
    ("mo-hinh", ["0,240", "0,251", "17,3%", "0,513", "0,148", "77,1%"]),
    ("thu-review", ["python scripts/run_demo.py"])])
def test_page_shows_reported_numbers(page, expected, tmp_path):
    dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp_path}", "--virtual-time-budget=3000",
                          "--dump-dom", f"{(WEB / 'index.html').as_uri()}#{page}"], capture_output=True, encoding="utf-8", timeout=60).stdout
    shown = unescape(re.sub(r"<[^>]+>", "", re.sub(r"<(script|style)\b.*?</\1>", "", dom, flags=re.S)))
    assert [n for n in expected if n not in shown] == []
    assert not re.search(r"NaN|undefined|\[object", shown)


@pytest.mark.skipif(CHROME is None, reason="không có Chrome hay Edge")
def test_arrow_key_changes_page_after_using_a_toggle(tmp_path):
    """Vừa bấm nút chuyển biểu đồ xong thì phím mũi tên vẫn phải sang trang sau."""
    web = shutil.copytree(WEB, tmp_path / "web")
    page = web / "index.html"
    page.write_text(page.read_text(encoding="utf-8") + """<script>addEventListener("load", () => {
        const b = document.querySelector(".toggle button"); b.focus(); b.click();
        document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
        document.body.dataset.after = document.activeElement.closest(".toggle") ? location.hash : "nút không giữ focus"; });</script>""", encoding="utf-8")
    dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp_path / 'chrome'}", "--virtual-time-budget=3000",
                          "--dump-dom", f"{page.as_uri()}#quan-he"], capture_output=True, encoding="utf-8", timeout=60).stdout
    assert re.search(r'data-after="([^"]*)"', dom).group(1) == "#mo-hinh"


OWN_SERVER = 'fetch("/api/" + path'            # trang thử viết review chỉ gọi server trên chính máy này


def test_runs_offline_and_every_file_exists():
    for p in CODE:
        t = p.read_text(encoding="utf-8")
        assert not re.search(r"(src|href)=[\"']https?:|url\([\"']?https?:|@import|fetch\(|XMLHttpRequest|type=\"module\"", t.replace(OWN_SERVER, "") if p.name == "try.js" else t), p.name
    linked = re.findall(r'(?:src|href)="(?!data:)([^"#]+)"', (WEB / "index.html").read_text(encoding="utf-8"))
    fonts = re.findall(r"url\((fonts/[^)]+)\)", (WEB / "style.css").read_text(encoding="utf-8"))
    assert [f for f in linked + fonts if not (WEB / f).exists()] == []
    assert {p.name for p in (WEB / "fonts").glob("*.woff2")} == {Path(f).name for f in fonts}
    assert {p.relative_to(WEB).as_posix() for p in WEB.rglob("*.js")} == {f for f in linked if f.endswith(".js")}


def test_three_sets_share_one_shape():
    d, p = data.comparison(), data.operating_points()
    assert len(d) == 3 * 2 * 5 and d[["ap", "auc", "filter_rate"]].notna().all().all()
    assert len(p) == 30 and p.notna().all().all()
    test = p[p["set"] == data.TEST]                            # công thức suy tỷ lệ gắn cờ phải khớp số đã ghi trong bảng Test
    assert (test["recall"] * test["filter_rate"] / test["precision"] - test["flagged"]).abs().max() < 1e-3


def test_reads_only_summary_tables():
    touches = re.compile(r"interim|yelpzip_other|final_test|evaluate_test|evaluate_other_region|load_labels|read_parquet")
    assert [p.name for p in (WEB.parent).glob("*.py") if touches.search(p.read_text(encoding="utf-8"))] == []


def test_wording_and_no_user_ids():
    for p in CODE:
        t = p.read_text(encoding="utf-8")
        assert not re.search(r"review giả\b(?! lập)|spam|gian lận|YelpChi|user_id|giai đoạn", t, re.I), p.name
