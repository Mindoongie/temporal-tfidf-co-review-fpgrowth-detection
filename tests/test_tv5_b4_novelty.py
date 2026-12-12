"""TV5 (Chi) — Unit/smoke tests cho B4: Isolation Forest & LOF novelty."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.models.novelty import (  # noqa: E402
    score_novelty,
    select_feature_columns,
    train_novelty_detector,
)


def _normal(rng: np.random.Generator, n: int, d: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n, d)),
        columns=[f"fpg_f{i}" for i in range(d)],
    )


def test_select_feature_columns_uses_b2_b3_prefixes():
    df = pd.DataFrame({
        "review_id": ["r1"],
        "snapshot_id": ["s"],
        "pair_a": [1.0],
        "fpg_b": [2.0],
        "gcs_c": [3.0],
        "tmp_d": [4.0],
        "label": [1],
    })
    assert select_feature_columns(df) == ["pair_a", "fpg_b", "gcs_c", "tmp_d"]
    with pytest.raises(ValueError):
        select_feature_columns(df, prefixes=("unknown_",))


def test_isolation_forest_flags_outliers_and_is_deterministic():
    rng = np.random.default_rng(7)
    train = _normal(rng, 300)
    val = pd.concat([
        _normal(rng, 20),
        pd.DataFrame(rng.normal(8.0, 0.5, size=(5, 4)),
                     columns=train.columns),
    ], ignore_index=True)

    det = train_novelty_detector(train, method="isolation_forest",
                                 params={"n_estimators": 120})
    scores = score_novelty(det, val)
    assert np.isfinite(scores).all()
    assert scores[-5:].mean() > scores[:20].mean()

    det2 = train_novelty_detector(train, method="isolation_forest",
                                  params={"n_estimators": 120})
    assert np.allclose(scores, score_novelty(det2, val))


def test_lof_novelty_flags_outliers():
    rng = np.random.default_rng(11)
    train = _normal(rng, 200)
    val = pd.concat([
        _normal(rng, 10),
        pd.DataFrame(rng.normal(9.0, 0.3, size=(5, 4)),
                     columns=train.columns),
    ], ignore_index=True)

    det = train_novelty_detector(train, method="lof",
                                 params={"n_neighbors": 15})
    scores = score_novelty(det, val)
    assert det["model"].novelty is True
    assert np.isfinite(scores).all()
    assert scores[-5:].mean() > scores[:10].mean()


def test_novelty_handles_nan_inf_and_missing_columns():
    rng = np.random.default_rng(3)
    train = _normal(rng, 50)
    train.iloc[0, 0] = np.nan
    train.iloc[1, 1] = np.inf
    det = train_novelty_detector(train, method="isolation_forest",
                                 params={"n_estimators": 40})
    val = _normal(rng, 5)
    val.iloc[0, 0] = -np.inf
    assert np.isfinite(score_novelty(det, val)).all()

    with pytest.raises(ValueError):
        score_novelty(det, val.drop(columns=[train.columns[0]]))


def test_b4_script_writes_scores_and_report(tmp_path: Path):
    rng = np.random.default_rng(5)
    n_train, n_val = 40, 8
    frames = []
    for i in range(n_train + n_val):
        frames.append({
            "review_id": f"r{i}",
            "fpg_has_group": float(i < n_train),
            "pair_max_jaccard": float(rng.random()),
            "tmp_burst_excess": float(rng.random()),
        })
    feats = pd.DataFrame(frames)
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    feats[["review_id", "fpg_has_group"]].to_parquet(
        features_dir / "features_group.parquet", index=False)
    feats[["review_id", "pair_max_jaccard", "tmp_burst_excess"]].to_parquet(
        features_dir / "features_pairs.parquet", index=False)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pd.DataFrame({
        "review_id": [f"r{i}" for i in range(n_train, n_train + n_val)],
        "user_id": [f"u{i}" for i in range(n_val)],
        "product_id": [f"p{i}" for i in range(n_val)],
        "timestamp": ["2020-01-01"] * n_val,
        "label": [0, 1, 0, 1, 0, 0, 0, 0],
        "synthetic_group_id": [None, "g1", None, "g2", None, None, "g3", None],
        "synthetic_kind": [None, "attack", None, "promotion", None, None,
                           "control", None],
        "is_synthetic": [False, True, False, True, False, False, True, False],
        "is_control": [False, False, False, False, False, False, True, False],
        "is_collusion": [None, True, None, True, None, None, False, None],
    }).to_csv(run_dir / "scores_val.csv", index=False)
    (run_dir / "run_summary.json").write_text(json.dumps({
        "dataset": "toy",
        "seed": 1,
        "mixed_metrics": {"B3_logistic_regression": {"auc_roc": 0.5,
                                                     "average_precision": 0.3}},
        "synthetic_metrics": {"B3_logistic_regression": {
            "auc_roc": 0.5, "average_precision": 0.1,
            "recall_at_mixed_threshold": 0.05}},
    }), encoding="utf-8")

    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_tv5_b4.py"),
         "--run-dir", str(run_dir), "--output-dir", str(out_dir),
         "--features-dir", str(features_dir),
         "--methods", "isolation_forest", "--n-estimators", "30",
         "--k-values", "2"],
        cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    assert proc.returncode == 0, proc.stderr

    summary = json.loads((out_dir / "b4_summary.json").read_text(encoding="utf-8"))
    assert summary["n_train"] == n_train
    assert summary["n_val"] == n_val
    assert "isolation_forest" in summary["methods"]
    scores = pd.read_csv(out_dir / "b4_scores_val.csv")
    assert "score_B4_isolation_forest" in scores.columns
    assert len(scores) == n_val
    assert (out_dir / "b4_comparison_val.csv").exists()
    assert (out_dir / "b4_report.md").exists()
