import pandas as pd
import pytest

from src.data.leakcheck import check_future_invariance, check_label_invariance, check_order_invariance
from src.data.mock import make_mock
from src.data.snapshot import LeakageError
from src.graph.features import graph_features


def test_graph_no_leak():
    reviews = make_mock(seed=1)["reviews"]
    sundays = pd.date_range(reviews.timestamp.min(), reviews.timestamp.max(), freq="W-SUN")
    full = graph_features(reviews)
    assert full.review_id.is_unique and set(full.review_id) == set(reviews.review_id)
    check_future_invariance(graph_features, reviews, [sundays[len(sundays) // 2], sundays[-5]], full=full)
    check_label_invariance(graph_features, reviews, full=full)
    check_order_invariance(graph_features, reviews, full=full)


def test_window_edges_and_weekly_batch():
    reviews = pd.DataFrame([
        ("old", "a", "C", "2024-01-05"),  # T-30, chỉ còn trong lịch sử
        ("edge", "b", "A", "2024-01-06"),  # T-29
        ("mon", "a", "A", "2024-01-29"),
        ("repeat", "a", "A", "2024-02-01"),
        ("other", "a", "B", "2024-02-02"),
        ("sat", "b", "B", "2024-02-03"),
        ("sun", "c", "A", "2024-02-04"),
        ("next", "c", "B", "2024-02-05"),
    ], columns=["review_id", "user_id", "product_id", "timestamp"])
    out = graph_features(reviews.sample(frac=1, random_state=1)).set_index("review_id")
    for rid in ["mon", "repeat", "sun"]:
        row = out.loc[rid]
        assert row.gra_reviewers_30d == 3
        assert row.gra_new_reviewer_ratio_30d == pytest.approx(2 / 3)
        assert row.gra_max_shared_30d == 2
        assert row.gra_max_jaccard_30d == pytest.approx(2 / 3)
        assert row.gra_has_group == row.gra_peer_count_30d == 1
        assert row.gra_density_30d == pytest.approx(5 / 6)
    assert out.loc["old", "gra_has_group"] == out.loc["old", "gra_density_30d"] == 0
    assert out.loc["next", "gra_max_shared_30d"] == 2
    with pytest.raises(LeakageError):
        graph_features(reviews.assign(snapshot_id="2024-02-04"))
