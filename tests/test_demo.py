"""Trang thử viết review: chấm trực tiếp cùng công thức với bảng đặc trưng, đầu vào sai bị chặn, server không để lộ file."""
import json
import os
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from html import unescape
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.anomaly import temporal_features
from src.behavior import behavior_features
from src.demo.live import DuplicateIndex, InputError, LiveScorer, past_reviews, write_graph
from src.demo.server import make_server
from src.patterns.attributes import review_items
from src.text.preprocess import clean_text
from src.text.text_features import TextFeatureExtractor

WEB = Path(__file__).resolve().parents[1] / "frontend" / "web"
CHROME = next((p for p in [shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chrome"),
                           os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
                           os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe")] if p and Path(p).exists()), None)

TODAY = pd.Timestamp("2014-07-20")
WORDS = "the food was great and service slow but dessert lovely pasta wine table waiter noisy cheap fresh salty warm cold".split()
NEW = {"n": 0, "first": 0, "last": 0, "habit": "mixed"}
OLD = {"n": 30, "first": 900, "last": 12, "habit": "mixed"}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Một thư mục demo nhỏ dựng từ dữ liệu giả."""
    d, rng = tmp_path_factory.mktemp("demo"), np.random.default_rng(0)
    n = 400
    r = pd.DataFrame({"review_id": [f"r{i}" for i in range(n)], "user_id": rng.integers(0, 90, n).astype(str), "product_id": rng.integers(0, 6, n).astype(str),
                      "timestamp": TODAY - pd.to_timedelta(rng.integers(0, 700, n), unit="D"), "rating": rng.integers(1, 6, n),
                      "text": [" ".join(rng.choice(WORDS, rng.integers(8, 30))) for _ in range(n)]})
    clean = [clean_text(t) for t in r["text"]]
    ext = TextFeatureExtractor(svd_components=5, min_df=1).fit(r, clean)
    x = pd.concat([behavior_features(r), ext.transform(r, clean).drop(columns="review_id")], axis=1).drop(columns="review_id")
    y = (x["beh_n_reviews"] + rng.normal(0, 1, n) < 4).astype(int)
    m = lgb.LGBMClassifier(n_estimators=20, verbose=-1).fit(x, y)
    joblib.dump({"tfidf": ext.tfidf_, "svd": ext.svd_}, d / "text_transform.joblib")
    DuplicateIndex.write(d, clean)
    write_graph(d, r, TODAY)
    r[["product_id", "timestamp", "rating"]].to_parquet(d / "history.parquet", index=False)
    m.booster_.save_model(str(d / "model.txt"))
    s = m.predict_proba(x)[:, 1]
    o = np.argsort(s)
    np.savez(d / "validation.npz", score=s[o], label=y.to_numpy()[o])
    (d / "meta.json").write_text(json.dumps({"features": list(x), "threshold": .5, "today": str(TODAY.date()), "presets": [
        {"id": "new", "name": "Mới", "profile": NEW}, {"id": "old", "name": "Lâu năm", "profile": OLD}]}), encoding="utf-8")
    return LiveScorer(d), r, ext, m


def test_same_score_as_the_feature_tables(world):
    """Thêm review mới và lịch sử vào bảng lớn rồi tính cả bảng phải ra đúng điểm của đường chấm trực tiếp."""
    s, r, ext, m = world
    text = r["text"][7] + " really"
    past = past_reviews(OLD, TODAY).assign(text="")
    new = pd.DataFrame([{"user_id": "writer", "product_id": "3", "timestamp": TODAY, "rating": 5, "text": text}])
    table = pd.concat([r, past, new], ignore_index=True).assign(review_id=lambda d: [f"x{i}" for i in range(len(d))])
    x = pd.concat([behavior_features(table), ext.transform(table).drop(columns="review_id")], axis=1).tail(1)[s.names]
    a = s.score(text, 5, "3", OLD)
    raw = m.booster_.predict(x, raw_score=True)[0]
    base = m.booster_.predict(x, pred_contrib=True)[0, -1]
    b = a["branches"]
    assert b["P1"]["sum"] + b["P2"]["sum"] + base == pytest.approx(raw, abs=1e-6)
    for k in ("P1", "P2"):
        assert sum(f["c"] for f in b[k]["factors"]) + b[k]["rest"] == pytest.approx(b[k]["sum"], abs=1e-9)
    # P3, P4 của đường chấm trực tiếp phải trùng với cách tính cả bảng
    items = review_items(table).iloc[-1]
    have = {c.replace("=", ": ") for c in items.index[items.to_numpy(dtype=bool)]}
    assert b["P3"]["matched"] == sum(set(q.split(" + ")) <= have for q in s.rules["rule"])
    t = temporal_features(table).iloc[-1]
    assert (b["P4"]["week"], b["P4"]["month"], b["P4"]["writer"]) == tuple(int(t[c]) for c in ("tmp_prd_cnt_7d", "tmp_prd_cnt_30d", "tmp_usr_cnt_30d"))
    assert b["P4"]["z7"] == pytest.approx(t["tmp_prd_burst_z_7d"], nan_ok=True) or np.isnan(t["tmp_prd_burst_z_7d"])
    near = r[(r["product_id"] == "3") & (r["timestamp"] > TODAY - pd.Timedelta(days=30))]
    first = r.groupby("user_id")["timestamp"].min()
    assert b["P5"]["reviewers"] == near["user_id"].nunique()
    assert b["P5"]["fresh"] == (first[near["user_id"].unique()] > TODAY - pd.Timedelta(days=30)).sum()
    assert a["nDuplicates"] >= 1 and a["duplicates"][0]["sim"] >= .5


def test_profile_changes_only_the_writer(world):
    s = world[0]
    a, b = (s.score("The pasta was fresh and the waiter was lovely", 5, "3", p) for p in (NEW, OLD))
    assert a["above"] > b["above"] and a["people"] == b["people"]
    assert (a["people"][0]["above"], a["people"][1]["above"]) == (a["above"], b["above"])
    json.dumps(a, allow_nan=False)


def test_warns_when_not_english(world):
    ask = lambda t: world[0].score(t, 5, "3", NEW)["notEnglish"]     # noqa: E731
    assert ask("Quán này ngon lắm, nhân viên phục vụ rất nhiệt tình")
    assert not ask("The food was great and the service slow")


def test_new_one_star_account_matches_the_reported_rule(world):
    b = world[0].score("Rude staff and cold food", 1, "3", NEW)["branches"]["P3"]
    assert 0 < b["matched"] <= b["total"] and any("số sao: 1" in r["rule"] for r in b["rules"])


def test_past_reviews_follow_the_profile():
    p = past_reviews(OLD, TODAY)
    ago = (TODAY - p["timestamp"]).dt.days
    assert (len(p), ago.max(), ago.min()) == (30, 900, 12)
    assert past_reviews(NEW, TODAY).empty


@pytest.mark.parametrize("change", [{"text": "  "}, {"text": "!!! 123"}, {"text": None}, {"text": "a " * 3000}, {"stars": 0}, {"stars": "5"}, {"stars": True}, {"place": "999"}, {"place": []},
                                    {"profile": None}, {"profile": {"n": 501}}, {"profile": {"n": 3, "first": 1, "last": 5}}, {"profile": {"n": 1, "first": 5, "last": 1}},
                                    {"profile": {"n": 2, "habit": "x"}}, {"profile": {"n": float("inf")}}])
def test_bad_input_is_explained(world, change):
    q = {"text": "good food here", "stars": 5, "place": "3", "profile": NEW} | change
    with pytest.raises(InputError):
        world[0].score(**q)


def test_server_scores_and_hides_other_files(world, tmp_path):
    for f in ("frontend/web/index.html", "outputs/ui/manifest.js", "data/secret.csv", "outputs/demo/meta.json"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("ok")
    server = make_server(world[0], 0, tmp_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(path, body=None, **headers):
        q = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", body, headers={"Content-Type": "application/json"} | headers)
        try:
            with urllib.request.urlopen(q) as a:
                return a.status, a.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    try:
        assert ask("/")[0] == ask("/outputs/ui/manifest.js")[0] == 200
        for hidden in ("/data/secret.csv", "/outputs/demo/meta.json", "/frontend/web/../../data/secret.csv", "/frontend/web/%2e%2e/%2e%2e/data/secret.csv", "/frontend/web/", "/data/"):
            assert ask(hidden)[0] == 404, hidden
        assert ask("/api/options", Host="evil.example")[0] == 403
        good = json.dumps({"text": "good food here", "stars": 5, "place": "3", "profile": NEW}).encode()
        code, body = ask("/api/score", good)
        assert code == 200 and "flagged" in json.loads(body)
        assert ask("/api/score", good, **{"Content-Type": "text/plain"})[0] == 415
        assert ask("/api/score", b"{")[0] == ask("/api/score", b"[]")[0] == ask("/api/score", b"{}")[0] == 400
    finally:
        server.shutdown()
        server.server_close()


def test_public_mode_accepts_the_tunnel_but_not_review_texts(tmp_path):
    for f in ("frontend/web/index.html", "outputs/ui/manifest.js", "data/secret.csv"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("ok")

    class Fake:
        def options(self):
            return {}

    def codes(public):
        server = make_server(Fake(), 0, tmp_path, public=public)
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def ask(path, host):
            try:
                with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", headers={"Host": host})) as a:
                    return a.status
            except urllib.error.HTTPError as e:
                return e.code
        try:
            link = "some-words.trycloudflare.com"
            return [ask("/frontend/web/index.html", link), ask("/api/options", link), ask("/outputs/ui/manifest.js", link),
                    ask("/outputs/ui/manifest.js", "127.0.0.1"), ask("/data/secret.csv", link), ask("/", "trycloudflare.com.evil.example")]
        finally:
            server.shutdown()
            server.server_close()
    assert codes(True) == [200, 200, 404, 404, 404, 403]
    assert codes(False) == [403, 403, 403, 200, 403, 403]


@pytest.mark.skipif(CHROME is None, reason="không có Chrome hay Edge")
def test_page_shows_five_branches(world, tmp_path):
    """Bấm mẫu chê 1 sao rồi Kiểm tra: đủ năm nhánh, không lộ giá trị thô của JavaScript."""
    page = shutil.copytree(WEB, tmp_path / "frontend" / "web") / "index.html"
    page.write_text(page.read_text(encoding="utf-8") + """<script>(async () => { while (!document.querySelector(".samples button")) await new Promise(r => setTimeout(r, 50));
        document.querySelectorAll(".samples button")[2].click(); document.querySelector(".send").click(); })()</script>""", encoding="utf-8")
    server = make_server(world[0], 0, tmp_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp_path / 'chrome'}", "--virtual-time-budget=8000", "--dump-dom",
                              f"http://127.0.0.1:{server.server_port}/frontend/web/index.html#thu-review"], capture_output=True, encoding="utf-8", timeout=90).stdout
    finally:
        server.shutdown()
        server.server_close()
    shown = unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style)\b.*?</\1>", "", dom, flags=re.S)))
    assert re.findall(r'<section class="branch"><header><b>(P\d)</b>', dom) == ["P1", "P2", "P3", "P4", "P5"]
    assert "Không tính vào điểm" in shown and "số sao: 1" in shown
    assert not re.search(r"NaN|undefined|null|false|\[object", shown)
