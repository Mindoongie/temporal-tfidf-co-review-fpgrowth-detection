"""Smoke test end-to-end cho scripts/evaluate_group_recovery.py trên artifact giả lập."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_script_writes_reports(tmp_path: Path):
    run_dir = tmp_path / "run"
    gt_dir = run_dir / "ground_truth"
    gt_dir.mkdir(parents=True)

    pd.DataFrame({
        "group_id": ["g1", "g2"],
        "snapshot_id": ["truth", "truth"],
        "method": ["synthetic_attack", "synthetic_control"],
        "size": [2, 2],
        "support": [1, 1],
    }).to_csv(gt_dir / "groups.csv", index=False)
    pd.DataFrame({
        "group_id": ["g1", "g1", "g2", "g2"],
        "user_id": ["a", "b", "h", "i"],
    }).to_csv(gt_dir / "group_members.csv", index=False)

    (run_dir / "group_candidates.json").write_text(json.dumps({
        "candidates": [
            {"group_id": "c1", "user_ids": ["a", "b"], "product_ids": ["p1"],
             "support": 5, "mined_through": "2020-01-01T00:00:00Z"},
            {"group_id": "c2", "user_ids": ["h", "i"], "product_ids": ["p2"],
             "support": 4, "mined_through": "2020-01-01T00:00:00Z"},
            {"group_id": "c3", "user_ids": ["x", "y"], "product_ids": ["p3"],
             "support": 9, "mined_through": "2020-01-01T00:00:00Z"},
        ]
    }), encoding="utf-8")
    pd.DataFrame([
        {"review_id": "r1", "user_id": "a", "product_id": "p1",
         "timestamp": "2020-02-01", "score_M5_logistic_regression": 0.9},
        {"review_id": "r2", "user_id": "h", "product_id": "p2",
         "timestamp": "2020-02-01", "score_M5_logistic_regression": 0.8},
        {"review_id": "r3", "user_id": "x", "product_id": "p3",
         "timestamp": "2020-02-01", "score_M5_logistic_regression": 0.1},
    ]).to_csv(run_dir / "scores_val.csv", index=False)
    (run_dir / "run_summary.json").write_text(json.dumps({
        "dataset": "toy",
        "seed": 1,
        "injection": {"n_injected": 4, "n_collusion_groups": 1, "n_control_groups": 1},
        "mixed_metrics": {},
        "synthetic_metrics": {"M5_logistic_regression": {"average_precision": 0.5}},
    }), encoding="utf-8")

    out_dir = tmp_path / "out"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate_group_recovery.py"),
         "--run-dir", str(run_dir), "--output-dir", str(out_dir),
         "--taus", "0.5", "0.8"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )

    summary = json.loads((out_dir / "group_recovery_summary.json").read_text(encoding="utf-8"))
    assert summary["n_gt_collusion"] == 1
    assert summary["recovery_at_selected_tau"]["candidate_recall"] == 1.0
    assert summary["recovery_at_selected_tau"]["micro_member_precision"] == 1.0
    assert (out_dir / "tau_curve.csv").exists()
    assert (out_dir / "group_recovery.json").exists()
    assert (out_dir / "group_recovery_report.md").exists()
