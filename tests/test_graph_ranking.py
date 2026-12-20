"""Kiểm tra mô hình ngẫu nhiên và giao thức chọn ngưỡng trên dữ liệu tự tạo."""
from itertools import product
from math import log10

import pandas as pd
import pytest

from src.data.config import PROJECT_ROOT, load_config
from src.eval.graph_ranking import (
    paired_intervals, pooled, ranked, run_ranking, scored_alerts, select_thresholds, validate_seeds,
)
from src.eval.graph_recovery import FINAL, weekly_alerts
from src.graph.group_scores import WindowGraph


def frame(pairs):
    rows = pd.DataFrame(pairs, columns=["user_id", "product_id"])
    return rows.assign(review_id="r" + rows.index.astype(str), rating=5,
                       timestamp=pd.Timestamp("2024-01-14"), split="val")


def test_exact_null_distribution_and_repeated_edges():
    # 4 trong 8 đầu cạnh đích thuộc X, Y. Cả 4 đầu nguồn từ a, b đều nối vào X, Y.
    rows = frame([*product("ab", "XY"), *product("cd", "ZW"), ("a", "X")])
    group = dict(user_ids=["a", "b"], product_ids=["X", "Y"])
    scores = WindowGraph(rows).scores(group, rows[rows.user_id.isin(["a", "b"])],
                                      pd.Timestamp("2024-01-08"))
    assert scores["edges_expected"] == 2
    assert scores["edges_observed"] == 4
    assert scores["null_score"] == pytest.approx(log10(70))
    assert scores["popularity"] == scores["focus"] == scores["agreement"] == 1
    assert scores["combined"] == pytest.approx(log10(70) / 2)


def test_popular_places_have_less_surprising_overlap():
    group = dict(user_ids=["a", "b"], product_ids=["X", "Y"])
    internal = frame(product("ab", "XY"))
    end = pd.Timestamp("2024-01-08")
    sparse = frame([*product("ab", "XY"), ("c", "Z"), ("d", "W")])
    busy = frame([*product("ab", "XY"), ("c", "X"), ("d", "Y")])
    a = WindowGraph(sparse).scores(group, internal, end)
    b = WindowGraph(busy).scores(group, internal, end)
    assert a["popularity"] > b["popularity"]
    assert a["null_score"] > b["null_score"] == 0


def test_weekly_scores_ignore_ids_order_labels_and_future():
    rows = frame([*product("abc", "XYZ"), *product("ef", "UV")])
    rows.loc[rows.product_id == "X", "timestamp"] = pd.Timestamp("2024-01-07")
    rows.loc[rows.product_id == "X", "split"] = "train"
    later = frame(product("abc", "W")).assign(timestamp=pd.Timestamp("2024-01-15"))
    full = pd.concat([rows, later], ignore_index=True).sample(frac=1, random_state=8)
    full = full.assign(label=1, label_raw="Y", review_id="x" + full.index.astype(str),
                       synthetic_kind="attack", is_control=True)
    expected, = scored_alerts(rows)
    other, = [a for a in scored_alerts(full) if a["mined_through"] == "2024-01-14"]
    for k in expected.keys() - {"review_ids", "window_review_ids"}:
        assert expected[k] == other[k]
    assert expected["returning_share"] == 1
    original = list(weekly_alerts(rows, {}, compare=False))
    assert {a["method"] for a in original} >= {FINAL, "recurring"}
    for a in original:
        if a["method"] == FINAL:
            assert all(a[k] == expected[k] for k in a)


def test_ranking_threshold_applies_before_grouping():
    a = dict(method=FINAL, user_ids=["a", "b"], support=3, combined=4.0,
             review_ids=["first"], mined_through="2024-01-07")
    b = dict(a, combined=8.0, review_ids=["later"], mined_through="2024-01-14")
    c = dict(a, user_ids=["c", "d"], combined=7.0, review_ids=["other"])
    alerts, covered = ranked([a, b, c], "combined", 7)
    assert [r["combined"] for r in alerts] == [8, 7]
    assert covered == {"later", "other"}


def test_threshold_constraint_and_seed_separation():
    data = pd.DataFrame([dict(method="combined", threshold=t, scenario=case,
                              matched=n, groups=10, candidates=total, controls=2,
                              false_alarms=0, target_recall=0.0, review_coverage=0.0)
                         for t, case, n, total in [(0, "normal", 9, 25), (0, "hard", 8, 25),
                                                   (1, "normal", 10, 10), (1, "hard", 7, 7)]])
    curve = pooled(data)
    assert select_thresholds(curve, 0.8).iloc[0].threshold == 0
    assert not select_thresholds(curve, 0.9).iloc[0].feasible
    config = load_config(PROJECT_ROOT / "configs/synthetic.yaml")
    validate_seeds(config)
    for seed in [config["ranking"]["development"][0], config["evaluation"]["priority_seeds"][0]]:
        config["ranking"]["holdout"] = [seed]
        with pytest.raises(ValueError, match="Seed"):
            validate_seeds(config)


def test_bootstrap_pairs_same_seeds_even_when_shuffled():
    trials = pd.DataFrame([dict(method=m, scenario="normal", seed=i, matched=i, candidates=6, groups=5)
                           for m in ("baseline", "combined") for i in range(1, 6)])
    ci = paired_intervals(trials.sample(frac=1, random_state=7), draws=100)
    assert ci.delta_low.eq(0).all() and ci.delta_high.eq(0).all()


def test_ranking_experiment_on_mock(monkeypatch, tmp_path):
    train = frame([(f"u{i}", f"p{(i+j) % 30}") for i in range(60) for j in range(3)])
    train = train.assign(timestamp=pd.Timestamp("2024-01-01"), split="train")
    val = frame([(f"v{i}", "p0") for i in range(42)])
    val = val.assign(timestamp=pd.date_range("2024-01-08", periods=42),
                     review_id="v" + val.index.astype(str))
    monkeypatch.setattr("src.eval.graph_ranking.experiment_data",
                        lambda _: pd.concat([train, val], ignore_index=True))
    cfg = load_config(PROJECT_ROOT / "configs/synthetic.yaml")
    cfg["injection"].update(n_collusion_groups=2, n_control_groups=1)
    cfg["ranking"].update(development=[1], holdout=[2])
    cfg["ranking"]["thresholds"] = {k: [0, 1000] for k in cfg["ranking"]["thresholds"]}
    summary = run_ranking("mock", cfg, tmp_path)
    assert len(summary) == 15
    assert len(pd.read_csv(tmp_path / "intervals.csv")) == 36
    assert "combined" in pd.read_csv(tmp_path / "weekly_scores.csv")
    assert set(pd.read_csv(tmp_path / "by_seed.csv").seed) == {2}
    assert set(summary.scenario) == {"normal", "five_star", "long_five_star"}
    assert summary.precision.between(0, 1).all()
