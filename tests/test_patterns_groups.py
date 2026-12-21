"""P3: nhóm theo tuần, bảng nhóm và đặc trưng fpg_*."""
import pandas as pd
import pytest

from src.data.leakcheck import (check_feature_table, check_future_invariance, check_group_versions, check_label_invariance,
                                check_order_invariance)
from src.data.mock import make_mock
from src.data.schema import ALL_SCHEMAS, assert_valid, coerce
from src.data.snapshot import make_cutoffs
from src.patterns.group_features import FEATURES, group_features
from src.patterns.groups import MiningConfig, mine_group_versions, mine_once, versions_to_tables

CFG = MiningConfig(min_history_days=30, tx={"window_days": 28, "min_support": 3, "max_tx_size": 200})


@pytest.fixture(scope="module")
def reviews():
    return make_mock(n_users=400, n_products=25, n_reviews=1800, n_groups=4, seed=5, start="2010-01-01",
                     end="2010-12-31")["reviews"]


@pytest.fixture(scope="module")
def versions(reviews):
    return mine_group_versions(reviews, CFG)


def _active(versions, cutoff):
    last = {}
    for v in versions:                                   # đã theo thứ tự thời gian
        if pd.Timestamp(v["mined_through"]).tz_localize(None) <= cutoff:
            last[v["group_id"]] = v
    return {k: v for k, v in last.items() if v["support"]}


def test_weekly_mining_equals_mining_from_scratch(reviews, versions):
    assert versions
    n = 0
    for c in make_cutoffs(reviews["timestamp"], "W"):
        if c < reviews["timestamp"].min() + pd.Timedelta(days=CFG.min_history_days):
            continue
        want = {g["group_id"]: g for g in mine_once(reviews[reviews["timestamp"] <= c], CFG)}
        got = {k: {x: v[x] for x in ("group_id", "user_ids", "product_ids", "support")}
               for k, v in _active(versions, c).items()}
        assert got == want
        n += len(want)
    assert n > 50


def test_group_tables(reviews, versions):
    t = versions_to_tables(versions, reviews)
    for name, df in t.items():
        assert_valid(coerce(df, ALL_SCHEMAS[name]), ALL_SCHEMAS[name])
    live = [v for v in versions if v["support"]]
    assert check_group_versions(live, reviews) == len(live)
    x = t["group_reviews"].merge(reviews, on="review_id").merge(t["groups"], on="group_id")
    assert (x["timestamp"] <= pd.to_datetime(x["snapshot_id"])).all()
    # mọi thành viên có mặt ở mọi nhà hàng chung
    n = x.groupby("group_id")[["user_id", "product_id"]].nunique()
    assert (x.groupby("group_id").size() >= n["user_id"] * n["product_id"]).all()


def test_group_features_match_versions(reviews, versions):
    f = group_features(reviews, versions).set_index("review_id")
    week = reviews["timestamp"] + pd.to_timedelta(6 - reviews["timestamp"].dt.dayofweek, unit="D")
    for c, batch in reviews.groupby(week):
        act = _active(versions, c).values()
        for x in batch.itertuples():
            g = [v for v in act if x.user_id in v["user_ids"] and x.product_id in v["product_ids"]]
            m = lambda h: max((h(v) for v in g), default=0)
            assert f.loc[x.review_id, list(FEATURES)].tolist() == [
                float(bool(g)), len(g), m(lambda v: len(v["user_ids"])), m(lambda v: v["support"]),
                m(lambda v: len(v["product_ids"]))]
    assert f["fpg_has_group"].sum() > 0


def test_group_features_no_leak(reviews, versions):
    fn = lambda r: group_features(r, mine_group_versions(r, CFG))
    f = group_features(reviews, versions)
    sundays = pd.date_range(reviews["timestamp"].min(), reviews["timestamp"].max(), freq="W-SUN")
    check_feature_table(f, reviews, require_all=True)
    check_future_invariance(fn, reviews, [sundays[len(sundays) // 2], sundays[-5]], full=f)
    check_label_invariance(fn, reviews, full=f)
    check_order_invariance(fn, reviews, full=f)


def test_hot_transactions_are_rejected(reviews):
    with pytest.raises(ValueError, match="max_tx_size"):
        mine_group_versions(reviews, MiningConfig(tx={"window_days": 28, "min_support": 3, "max_tx_size": 5}))
