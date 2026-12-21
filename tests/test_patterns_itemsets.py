"""P3: rời rạc hóa thuộc tính, tổ hợp phổ biến và luật kết hợp."""
import itertools

import numpy as np
import pandas as pd
import pytest

from src.data.leakcheck import check_feature_table, check_future_invariance, check_label_invariance, check_order_invariance
from src.data.mock import make_mock
from src.patterns.attributes import BINS, review_items
from src.patterns.itemsets import (FEATURES, PatternExtractor, apply_rules, class_rules, closed_only, frequent_itemsets,
                                   rule_score)


@pytest.fixture(scope="module")
def reviews():
    return make_mock(n_users=600, n_products=30, n_reviews=2500, n_groups=4, seed=3)["reviews"]


@pytest.fixture(scope="module")
def sundays(reviews):
    return pd.date_range(reviews["timestamp"].min(), reviews["timestamp"].max(), freq="W-SUN")


@pytest.fixture(scope="module")
def ext(reviews, sundays):
    return PatternExtractor().fit(reviews[reviews["timestamp"] <= sundays[len(sundays) // 2]])


@pytest.fixture(scope="module")
def table():
    """Bảng mục ngẫu nhiên nhỏ để so với cách đếm vét cạn."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.random((203, 7)) < [0.7, 0.5, 0.5, 0.4, 0.3, 0.6, 0.2], columns=[f"{c}=1" for c in "abcdefg"])
    x["b=1"] = x["a=1"]                                  # hai mục luôn đi cùng nhau -> có tổ hợp không đóng
    return x, (rng.random(203) < 0.2 + 0.4 * (x["c=1"] & x["d=1"])).astype(int).to_numpy()


def _brute(x, min_count, max_len=7):
    a = x.to_numpy()
    sup = {frozenset(s): int(a[:, s].all(axis=1).sum()) for k in range(1, max_len + 1)
           for s in itertools.combinations(range(a.shape[1]), k)}
    return {s: c for s, c in sup.items() if c >= min_count}


def test_each_review_has_one_value_per_attribute(reviews):
    items = review_items(reviews)
    attr = np.array([c.split("=")[0] for c in items.columns])
    assert set(attr) == set(BINS)
    for a in BINS:
        assert (items.loc[:, attr == a].sum(axis=1) == 1).all()


def test_bin_edges():
    day = pd.Timestamp("2012-01-02")                     # thứ Hai
    text = ["a " * 25, "a " * 26, "x!", "x!!!", "x"]
    r = pd.DataFrame({"review_id": list("abcde"), "user_id": ["u", "u", "u", "v", "w"], "product_id": list("pqrst"),
                      "timestamp": [day, day, day + pd.Timedelta(days=5), day, day], "rating": [1, 5, 3, 4, 5], "text": text})
    x = review_items(r)
    on = lambda i: {c for c in x.columns if x.at[i, c]}
    assert {"độ dài=tới 25 từ", "user có=3-9 review", "user viết trong ngày=từ 2 review", "tuổi user=ngày đầu",
            "review khác của user=cực đoan vừa", "so với TB nhà hàng=chưa có để so"} <= on(0)
    assert "độ dài=26-50 từ" in on(1)
    assert {"chấm than=1-2 dấu", "tuổi user=1-30 ngày", "ngày viết=cuối tuần"} <= on(2)
    assert {"chấm than=từ 3 dấu", "review khác của user=chưa có", "user có=1 review"} <= on(3)


def test_frequent_and_closed_match_brute_force(table):
    x, _ = table
    want = _brute(x, 20)
    got = frequent_itemsets(x, 20)
    assert got == want
    closed = {s: c for s, c in want.items() if not any(s < t and want[t] == c for t in want)}
    assert closed_only(got) == closed and len(closed) < len(want)


def test_rules_match_brute_force(table):
    x, y = table
    r = class_rules(x, y, 1, min_count=10, max_len=3).set_index("itemset")
    a, base = x.to_numpy(), y.mean()
    want = _brute(x[y == 1], 10, 3)
    assert {frozenset(s) for s in r.index} == set(want)
    for s, row in r.iterrows():
        m = a[:, s].all(axis=1)
        assert (row["n"], row["n_target"]) == (m.sum(), y[m].sum())
        assert row["confidence"] == pytest.approx(y[m].mean()) and row["lift"] == pytest.approx(y[m].mean() / base)
        shorter = [y[a[:, t].all(axis=1)].mean() for k in range(1, len(s)) for t in itertools.combinations(s, k)]
        assert row["best_shorter"] == pytest.approx(max([base] + shorter))
    again = apply_rules(r.reset_index(), x, y)           # áp lại đúng bảng đã tìm phải ra đúng số cũ
    for c in ("n", "n_target", "support", "confidence", "lift"):
        assert np.allclose(again[c], r[c])
    score = rule_score(r.reset_index(), x, base)
    want_score = [max([base] + [c for s, c in r["confidence"].items() if a[i, s].all()]) for i in range(len(x))]
    assert np.allclose(score, want_score)


def test_pattern_features_match_definition(reviews, ext):
    r = reviews.iloc[-40:]
    x = review_items(reviews).iloc[-40:].to_numpy()
    f = ext.transform(reviews).iloc[-40:].reset_index(drop=True)
    for i in range(len(r)):
        hit = [(len(s), sup, lift) for s, sup, lift in ext.patterns_ if x[i, s].all()]
        pairs = [v for (a, b), v in ext.pair_lift_.items() if x[i, a] and x[i, b]]
        assert len(pairs) == len(BINS) * (len(BINS) - 1) // 2
        want = [len(hit), max((h[1] for h in hit), default=0), sum(h[1] for h in hit) / len(ext.patterns_),
                max((h[0] for h in hit), default=0), max((h[2] for h in hit), default=0), min(pairs)]
        assert np.allclose(f.loc[i, list(FEATURES)].to_numpy(dtype=float), want, rtol=1e-5)


def test_pattern_features_no_leak(reviews, ext, sundays):
    f = ext.transform(reviews)
    check_feature_table(f, reviews, require_all=True)
    check_future_invariance(ext.transform, reviews, [sundays[len(sundays) // 2], sundays[-5]], full=f)
    check_label_invariance(ext.transform, reviews, full=f)
    check_order_invariance(ext.transform, reviews, full=f)


def test_fit_ignores_label_and_order_and_rejects_other_splits(reviews, ext, sundays):
    train = reviews[reviews["timestamp"] <= sundays[len(sundays) // 2]]
    refit = lambda r: PatternExtractor().fit(r).transform(r)
    f = refit(train)
    check_label_invariance(refit, train, full=f)
    check_order_invariance(refit, train, full=f)
    with pytest.raises(ValueError):
        PatternExtractor().fit(train.assign(split=["val"] + ["train"] * (len(train) - 1)))
