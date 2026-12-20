"""Kiểm tra trên dữ liệu tự tạo, không cần file Yelp."""
import json
from itertools import product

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


def test_weekly_alerts_ignore_order_and_review_ids():
    rows = example()
    shuffled = rows.sample(frac=1, random_state=7).reset_index(drop=True)
    new_ids = [f"x{i}" for i in range(len(rows))]
    original_ids = dict(zip(new_ids, shuffled.review_id))
    shuffled["review_id"] = new_ids

    def signatures(frame, mapping):
        return sorted(
            (a["method"], a["mined_through"], sorted(a["user_ids"]), sorted(a["product_ids"]),
             a["support"], a["density"], sorted(mapping.get(i, i) for i in a["review_ids"]))
            for a in recovery.weekly_alerts(frame, {})
        )

    assert signatures(rows, {}) == signatures(shuffled, original_ids)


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
    config["evaluation"].update(calibration_seeds=[1], confirmation_seeds=[1])
    with pytest.raises(ValueError, match="seed"):
        recovery.run_experiment("mock", config, tmp_path)
    config["evaluation"]["confirmation_seeds"] = [2]
    recovery.run_experiment("mock", config, tmp_path)
    metrics = pd.read_csv(tmp_path / "by_seed.csv")
    assert set(metrics.loc[metrics.phase == "confirmation", "seed"]) == {2}
    assert set(pd.read_csv(tmp_path / "tau_curve.csv").seed) == {1}
    selected = json.loads((tmp_path / "selection.json").read_text())
    assert selected["method"] == recovery.FINAL and selected["n_gt"] == 2
    assert len(read_table(tmp_path / "2", "groups")) == 3
    assert metrics.n_gt.eq(2).all() and metrics.control_n.eq(1).all()
    assert metrics.candidate_precision.between(0, 1).all()
    assert metrics.coverage.between(0, 1).all()
