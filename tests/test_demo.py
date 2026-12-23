"""Trang thử viết review: chấm trực tiếp cùng công thức với bảng đặc trưng, đầu vào sai bị chặn, server không để lộ file."""
import json
import threading
import urllib.error
import urllib.request

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.behavior import behavior_features
from src.demo.live import DuplicateIndex, InputError, LiveScorer, past_reviews
from src.demo.server import make_server
from src.text.preprocess import clean_text
from src.text.text_features import TextFeatureExtractor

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
    assert sum(f["c"] for f in a["factors"]) + a["rest"] + base == pytest.approx(raw, abs=1e-6)
    assert a["branches"]["P1"] + a["branches"]["P2"] + base == pytest.approx(raw, abs=1e-6)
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
