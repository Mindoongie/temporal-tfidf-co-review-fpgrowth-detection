"""P5: chốt τ & phục hồi nhóm."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.synthetic_injection import (  # noqa: E402
    group_recovery_curve,
    match_groups,
    select_tau,
    top_k_recovery_by_score,
)


def _groups() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict]]:
    groups = pd.DataFrame({
        "group_id": ["g1", "g2", "g3"],
        "snapshot_id": ["truth"] * 3,
        "method": ["synthetic_attack", "synthetic_promotion", "synthetic_control"],
        "size": [3, 3, 2],
        "support": [2, 2, 1],
    })
    members = pd.DataFrame({
        "group_id": ["g1", "g1", "g1", "g2", "g2", "g2", "g3", "g3"],
        "user_id": ["a", "b", "c", "d", "e", "f", "h", "i"],
    })
    candidates = [
        {"group_id": "c1", "user_ids": {"a", "b", "c"}, "product_ids": {"p1"},
         "support": 10, "mined_through": pd.Timestamp("2020-01-01")},
        {"group_id": "c2", "user_ids": {"d", "e"}, "product_ids": {"p2"},
         "support": 9, "mined_through": pd.Timestamp("2020-01-01")},
        {"group_id": "c3", "user_ids": {"h", "i"}, "product_ids": {"p3"},
         "support": 8, "mined_through": pd.Timestamp("2020-01-01")},
        {"group_id": "c4", "user_ids": {"x", "y", "z"}, "product_ids": {"p4"},
         "support": 100, "mined_through": pd.Timestamp("2020-01-01")},
        {"group_id": "c5", "user_ids": {"a", "b"}, "product_ids": {"p5"},
         "support": 7, "mined_through": pd.Timestamp("2020-01-01")},
    ]
    return groups, members, candidates, groups["group_id"].tolist()


def test_curve_reports_candidate_and_member_metrics_separately():
    groups, members, candidates, _ = _groups()
    collusion = groups[groups["method"].isin(["synthetic_attack", "synthetic_promotion"])]
    control = groups[groups["method"] == "synthetic_control"]

    curve = group_recovery_curve(
        collusion, members, candidates, [0.9, 0.8, 0.6], control_groups=control
    )
    assert list(curve["tau"]) == [0.6, 0.8, 0.9]

    row_06 = curve.loc[curve["tau"] == 0.6].iloc[0]
    assert row_06["n_gt"] == 2
    assert row_06["n_matched"] == 2
    assert row_06["candidate_recall"] == pytest.approx(1.0)
    assert row_06["candidate_precision"] == pytest.approx(2 / 5)
    # c1 khớp g1 (3/3) và c2 khớp g2 (2/3): micro P=5/5, micro R=5/6.
    assert row_06["micro_member_precision"] == pytest.approx(1.0)
    assert row_06["micro_member_recall"] == pytest.approx(5 / 6)
    assert row_06["micro_member_f1"] == pytest.approx(2 * 1.0 * (5 / 6) / (1.0 + 5 / 6))
    assert row_06["control_matched"] == 1

    row_09 = curve.loc[curve["tau"] == 0.9].iloc[0]
    assert row_09["n_matched"] == 1
    assert row_09["candidate_recall"] == pytest.approx(0.5)
    assert row_09["macro_member_recall_all"] == pytest.approx((1.0 + 0.0) / 2)


def test_select_tau_respects_min_candidate_recall_and_tie_breaks_smaller_tau():
    groups, members, candidates, _ = _groups()
    collusion = groups[groups["method"].isin(["synthetic_attack", "synthetic_promotion"])]
    control = groups[groups["method"] == "synthetic_control"]
    curve = group_recovery_curve(
        collusion, members, candidates, [0.5, 0.6, 0.7, 0.8, 0.9], control_groups=control
    )
    selected = select_tau(curve, min_candidate_recall=0.9, metric="micro_member_f1")
    assert selected["feasible"] is True
    assert selected["tau"] == pytest.approx(0.6)  # hòa F1 với 0.5 -> chọn τ chặt hơn
    assert selected["candidate_recall"] == pytest.approx(1.0)

    # Lưới chỉ có τ cao (recall tối đa 0.5) -> không đạt 0.9, fallback toàn lưới.
    high_curve = group_recovery_curve(
        collusion, members, candidates, [0.8, 0.9], control_groups=control
    )
    fallback = select_tau(high_curve, min_candidate_recall=0.9)
    assert fallback["feasible"] is False
    assert fallback["tau"] == pytest.approx(0.9)  # hòa metric -> chọn τ chặt hơn


def test_one_to_one_matching_prevents_double_counting():
    groups = pd.DataFrame({
        "group_id": ["g1", "g2"],
        "snapshot_id": ["truth", "truth"],
        "method": ["synthetic_attack", "synthetic_attack"],
        "size": [2, 3],
        "support": [2, 3],
    })
    members = pd.DataFrame({
        "group_id": ["g1", "g1", "g2", "g2", "g2"],
        "user_id": ["a", "b", "a", "b", "c"],
    })
    candidates = [
        {"group_id": "c_big", "user_ids": {"a", "b", "c"}, "product_ids": {"p1"},
         "support": 5, "mined_through": pd.Timestamp("2020-01-01")},
        {"group_id": "c_small", "user_ids": {"a", "b"}, "product_ids": {"p1"},
         "support": 4, "mined_through": pd.Timestamp("2020-01-01")},
    ]
    rec = match_groups(groups, members, candidates, tau=0.6)
    assert rec["n_matched"] == 2
    by_gt = {m["gt_group_id"]: m for m in rec["matches"]}
    assert by_gt["g1"]["candidate_group_id"] == "c_small"
    assert by_gt["g2"]["candidate_group_id"] == "c_big"
    assert {m["candidate_group_id"] for m in rec["matches"]} == {"c_big", "c_small"}


def test_matching_maximizes_cardinality_with_dummy_columns():
    """τ phải được ưu tiên trước tổng Jaccard: không bỏ rơi cặp hợp lệ vì cặp khác.

    Bộ dữ liệu nhỏ dưới đây được đối chiếu bằng brute-force mọi phép gán 1–1, nên
    test bắt được lỗi Hungarian "tối đa tổng Jaccard" làm mất một cặp đạt ngưỡng.
    """
    from itertools import product

    groups = pd.DataFrame({
        "group_id": ["g1", "g2", "g3"],
        "snapshot_id": ["truth"] * 3,
        "method": ["synthetic_attack"] * 3,
        "size": [4, 3, 2],
        "support": [1, 1, 1],
    })
    members = pd.DataFrame({
        "group_id": ["g1"] * 4 + ["g2"] * 3 + ["g3"] * 2,
        "user_id": ["a", "b", "c", "d", "a", "b", "e", "f", "g"],
    })
    candidates = [
        {"group_id": "c1", "user_ids": {"a", "b", "c", "x"}, "product_ids": {"p1"},
         "support": 5, "mined_through": pd.Timestamp("2020-01-01")},
        {"group_id": "c2", "user_ids": {"a", "b", "d", "e"}, "product_ids": {"p2"},
         "support": 4, "mined_through": pd.Timestamp("2020-01-01")},
        {"group_id": "c3", "user_ids": {"f", "g", "h"}, "product_ids": {"p3"},
         "support": 3, "mined_through": pd.Timestamp("2020-01-01")},
        {"group_id": "c4", "user_ids": {"x", "y", "z", "w"}, "product_ids": {"p4"},
         "support": 2, "mined_through": pd.Timestamp("2020-01-01")},
    ]

    def jac(a: set[str], b: set[str]) -> float:
        return len(a & b) / len(a | b)

    gt_sets = {
        "g1": {"a", "b", "c", "d"},
        "g2": {"a", "b", "e"},
        "g3": {"f", "g"},
    }
    cand_sets = {c["group_id"]: set(c["user_ids"]) for c in candidates}

    for tau in (0.2, 0.4, 0.5, 0.6, 0.75):
        best = 0
        # Mỗi ground truth nhận một candidate hoặc None; candidate không lặp lại.
        for picked in product([None, *cand_sets], repeat=len(gt_sets)):
            used = [p for p in picked if p is not None]
            if len(used) != len(set(used)):
                continue
            count = sum(
                1 for gid, cid in zip(gt_sets, picked)
                if cid is not None and jac(gt_sets[gid], cand_sets[cid]) >= tau
            )
            best = max(best, count)

        rec = match_groups(groups, members, candidates, tau=tau)
        assert rec["n_matched"] == best, f"τ={tau}: {rec['n_matched']} != {best}"
        assert all(m["jaccard"] >= tau for m in rec["matches"])


def test_maximum_match_count_precedes_total_jaccard():
    # Mỗi tập có 3 người, hai tập kề nhau giao 1 người (Jaccard 0,2).
    # Ghép 4 cặp giống hệt sẽ bỏ lỡ cách ghép đủ 5 cặp kề nhau.
    def users(i):
        return [str(x) for x in range(2 * i, 2 * i + 3)]

    groups = pd.DataFrame({"group_id": [f"g{i}" for i in range(5)]})
    members = pd.DataFrame([(f"g{i}", u) for i in range(5) for u in users(i)],
                           columns=["group_id", "user_id"])
    candidates = [dict(group_id=f"c{i}", user_ids=users(i), mined_through="2020-01-05")
                  for i in range(1, 6)]
    result = match_groups(groups, members, candidates, tau=0.2)
    assert result["n_matched"] == 5
    assert all(m["jaccard"] == 0.2 for m in result["matches"])


def test_top_k_recovery_by_model_score():
    groups = pd.DataFrame({
        "group_id": ["g1"],
        "snapshot_id": ["truth"],
        "method": ["synthetic_attack"],
        "size": [2],
        "support": [1],
    })
    members = pd.DataFrame({"group_id": ["g1", "g1"], "user_id": ["a", "b"]})
    candidates = [
        {"group_id": "noise", "user_ids": {"x", "y"}, "product_ids": {"p1"},
         "support": 100, "mined_through": pd.Timestamp("2020-01-01")},
        {"group_id": "match", "user_ids": {"a", "b"}, "product_ids": {"p2"},
         "support": 1, "mined_through": pd.Timestamp("2020-01-01")},
    ]
    scores = {"noise": 0.99, "match": 0.10}
    rec = top_k_recovery_by_score(groups, members, candidates, scores,
                                  k_values=[1, 2], tau=0.5)
    assert rec["top_1"] == 0.0
    assert rec["top_2"] == 1.0
