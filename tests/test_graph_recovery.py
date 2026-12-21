"""Kiểm tra trên dữ liệu tự tạo, không cần file Yelp."""
import json
from itertools import product
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data.config import load_config, PROJECT_ROOT
from src.data.io import read_table
from src.eval import graph_recovery as recovery
from src.graph.restaurant_groups import restaurant_groups, weekly_windows


def example():
    rows = [(u, p, "2024-01-07", 5, "train") for u, p in product("abc", "XY")]
    rows += [(u, "Z", "2024-01-14", 4, "val") for u in "abc"]
    rows += [(u, "W", "2024-01-15", 5, "val") for u in "abc"]
    frame = pd.DataFrame(rows, columns=["user_id", "product_id", "timestamp", "rating", "split"])
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    frame["review_id"] = "r" + frame.index.astype(str)
    return frame


def test_weekly_detection_has_no_lookahead_or_labels():
    r = example()
    cutoff = pd.Timestamp("2024-01-14")
    partial = r[r.timestamp <= cutoff]
    before = list(recovery.weekly_alerts(partial, {}))
    full = list(recovery.weekly_alerts(r.assign(label=1, label_raw="x", is_control=True,
                                                synthetic_group_id="secret"), {}))
    assert before == [a for a in full if a["mined_through"] == "2024-01-14"]
    assert set(a["method"] for a in before) == set(recovery.METHODS)
    assert all(set(a["review_ids"]) == {"r6", "r7", "r8"} for a in before)
    assert all(a["product_ids"] == ["X", "Y", "Z"] for a in before)
    candidates, covered = recovery.summarize_alerts(full, recovery.FINAL)
    assert len(candidates) == 1 and candidates[0]["support"] == 4
    assert covered == set(r.loc[r.split == "val", "review_id"])


def official_example():
    """Lịch sử đủ dài để P3 khai phá: a, b cùng ghé X, Y trong Train rồi Z trong Validation."""
    rows = [(u, p, "2024-01-07", 5, "train") for u, p in product("ab", "XY")]
    rows += [("c", "X", "2024-04-07", 4, "train")]
    rows += [(u, "Z", "2024-04-14", 4, "val") for u in "ab"] + [("a", "Z", "2024-04-16", 4, "val")]
    rows += [(u, "W", "2024-04-23", 5, "val") for u in "ab"]
    frame = pd.DataFrame(rows, columns=["user_id", "product_id", "timestamp", "rating", "split"])
    frame["timestamp"] = pd.to_datetime(frame.timestamp)
    frame["review_id"] = "r" + frame.index.astype(str)
    return frame


def test_official_p3_alerts_match_group_versions_without_lookahead():
    rows, mining = official_example(), load_config()["mining"]
    full = list(recovery.official_alerts(rows, mining))
    assert [(a["mined_through"], a["product_ids"], a["support"], a["review_ids"]) for a in full] == [
        ("2024-04-14", ["X", "Y", "Z"], 3, ["r5", "r6"]),
        ("2024-04-21", ["X", "Y", "Z"], 3, ["r7"]),
        ("2024-04-28", ["W", "X", "Y", "Z"], 4, ["r8", "r9"]),
    ]
    assert all(set(a["user_ids"]) == {"a", "b"} for a in full)
    assert set(full[0]["window_review_ids"]) == {"r0", "r1", "r2", "r3", "r5", "r6"}
    past = rows[rows.timestamp <= "2024-04-21"].sample(frac=1, random_state=2)
    assert [a["mined_through"] for a in recovery.official_alerts(past, mining)] == ["2024-04-14", "2024-04-21"]
    # Không có nhóm nào thì không có cảnh báo, không báo lỗi.
    assert not list(recovery.official_alerts(rows[rows.user_id != "b"], mining))


def test_weekly_alerts_ignore_order_and_review_ids():
    rows = example()
    shuffled = rows.sample(frac=1, random_state=7).reset_index(drop=True)
    new_ids = [f"x{i}" for i in range(len(rows))]
    original_ids = dict(zip(new_ids, shuffled.review_id))
    shuffled["review_id"] = new_ids

    def signatures(frame, mapping):
        return sorted(
            (a["method"], a["mined_through"], sorted(a["user_ids"]), sorted(a["product_ids"]),
             a["support"], a["density"], sorted(mapping.get(i, i) for i in a["review_ids"]),
             sorted(mapping.get(i, i) for i in a["window_review_ids"]))
            for a in recovery.weekly_alerts(frame, {})
        )

    assert signatures(rows, {}) == signatures(shuffled, original_ids)


def test_recurring_requires_two_returning_members():
    rows = example().iloc[:9].copy()
    rows["timestamp"] = pd.Timestamp("2024-01-14")
    rows["split"] = "val"
    for n in (0, 1, 2):
        rows.loc[rows.user_id.isin(list("abc"[:n])) & rows.product_id.eq("X"), "timestamp"] = (
            pd.Timestamp("2024-01-07"))
        alerts = list(recovery.weekly_alerts(rows, {}, compare=False))
        assert any(a["method"] == recovery.FINAL for a in alerts)
        assert any(a["method"] == "recurring" for a in alerts) == (n >= 2)


def test_matching_needs_campaign_reviews_in_the_alert_window():
    rows = example()
    meta = pd.DataFrame([dict(group_id="g", kind="attack", is_control=False, size=3)])
    truth = SimpleNamespace(
        group_meta=meta,
        group_members=pd.DataFrame({"group_id": "g", "user_id": list("abc")}),
        group_products=pd.DataFrame({"group_id": "g", "product_id": ["W", "Z"]}),
        target=rows,
        injected=rows.iloc[[9, 10]].assign(synthetic_group_id="g", is_control=False),
    )
    alerts = list(recovery.weekly_alerts(rows, {}, compare=False))
    for cutoff, expected in [("2024-01-14", 0), ("2024-01-21", 1)]:
        current = [a for a in alerts if a["mined_through"] == cutoff]
        candidates, covered = recovery.summarize_alerts(current, recovery.FINAL)
        result, details = recovery.evaluate(truth, candidates, covered, 0.8, [10])
        assert result["n_matched"] == expected
        assert result["top_10"] == expected
        assert details[0]["hits"] == expected
        assert result["target_recall"] == expected / 2
        assert "campaign_hits" not in candidates[0]


def test_repeated_person_is_one_edge_and_mixed_stars_do_not_pass():
    r = example().iloc[:9].copy()
    few = r[r.user_id != "c"]
    assert not restaurant_groups(pd.concat([few, few]))
    r.loc[r.user_id == "b", "rating"] = 1
    alerts = list(recovery.weekly_alerts(r, {}, compare=False))
    assert {a["method"] for a in alerts} == {"graph", "graph_dense"}


def test_window_rejects_test_and_bad_split():
    r = example()
    with pytest.raises(ValueError, match="Train"):
        list(weekly_windows(r.assign(split="test")))
    with pytest.raises(ValueError, match="Test"):
        recovery.simulate(r.assign(split="test"), {}, 1)
    r.loc[0, "timestamp"] = pd.Timestamp("2024-01-09")
    with pytest.raises(ValueError, match="ranh giới"):
        list(weekly_windows(r))


def test_end_to_end_separate_seeds(tmp_path, monkeypatch):
    train = [(f"u{i}", f"p{(i+j) % 30}", "2024-01-01", (i % 5) + 1, "train")
             for i in range(60) for j in range(3)]
    val = [(f"v{i}", "p0", day, 3, "val")
           for i, day in enumerate(pd.date_range("2024-01-08", periods=35))]
    rows = pd.DataFrame(train + val, columns=["user_id", "product_id", "timestamp", "rating", "split"])
    rows["timestamp"] = pd.to_datetime(rows.timestamp)
    rows["review_id"] = rows.index.astype(str)
    monkeypatch.setattr(recovery, "experiment_data", lambda _: rows)
    config = load_config(PROJECT_ROOT / "configs/synthetic.yaml")
    config["injection"].update(n_collusion_groups=2, n_control_groups=1)
    config["evaluation"].update(calibration_seeds=[1], confirmation_seeds=[1], priority_seeds=[3])
    with pytest.raises(ValueError, match="seed"):
        recovery.run_experiment("mock", config, tmp_path)
    config["evaluation"]["confirmation_seeds"] = [2]
    with pytest.raises(ValueError, match="Seed"):
        recovery.check_priority(rows, config, 0.8, [2])
    recovery.run_experiment("mock", config, tmp_path)
    priority = pd.read_csv(tmp_path / "priority_by_seed.csv")
    assert set(priority.seed) == {3}
    assert set(priority.method) == {recovery.FINAL, "recurring"}
    assert set(priority.scenario) == {"normal", "five_star_controls"}
    assert "recurring" in pd.read_csv(tmp_path / "restaurant_alerts.csv")
    metrics = pd.read_csv(tmp_path / "by_seed.csv")
    assert set(metrics.loc[metrics.phase == "confirmation", "seed"]) == {2}
    assert set(pd.read_csv(tmp_path / "tau_curve.csv").seed) == {1}
    selected = json.loads((tmp_path / "selection.json").read_text())
    assert selected["method"] == recovery.FINAL and selected["n_gt"] == 2
    assert len(read_table(tmp_path / "2", "groups")) == 3
    assert set(metrics.method) == {recovery.OFFICIAL, *recovery.METHODS}
    assert metrics.n_gt.eq(2).all() and metrics.control_n.eq(1).all()
    assert metrics.candidate_precision.between(0, 1).all()
    assert metrics.coverage.between(0, 1).all()
