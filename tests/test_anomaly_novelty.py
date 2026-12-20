"""P4: Isolation Forest & LOF novelty."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.anomaly.novelty import (  # noqa: E402
    score_novelty,
    select_feature_columns,
    train_novelty_detector,
)


def _normal(rng: np.random.Generator, n: int, d: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n, d)),
        columns=[f"tmp_f{i}" for i in range(d)],
    )


def test_select_feature_columns_uses_default_prefixes():
    df = pd.DataFrame({
        "review_id": ["r1"],
        "snapshot_id": ["s"],
        "pair_a": [1.0],
        "fpg_b": [2.0],
        "gcs_c": [3.0],
        "tmp_d": [4.0],
        "tmp_e": [5.0],
        "label": [1],
    })
    assert select_feature_columns(df) == ["tmp_d", "tmp_e"]
    assert select_feature_columns(df, prefixes=("pair_", "fpg_")) == ["pair_a", "fpg_b"]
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
    assert (scores >= 0.0).all() and (scores <= 1.0).all()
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


def test_lof_subsample_calibration_and_determinism():
    rng = np.random.default_rng(21)
    train = _normal(rng, 260)
    val = pd.concat([
        _normal(rng, 15),
        pd.DataFrame(rng.normal(10.0, 0.4, size=(5, 4)),
                     columns=train.columns),
    ], ignore_index=True)

    params = {"n_neighbors": 15, "max_samples": 100, "cal_samples": 120, "random_state": 42}
    det1 = train_novelty_detector(train, method="lof", params=params)
    det2 = train_novelty_detector(train, method="lof", params=params)
    s1 = score_novelty(det1, val)
    s2 = score_novelty(det2, val)

    assert det1["n_fit_samples"] == 100
    assert len(det1["train_scores_sorted"]) == 120
    assert np.allclose(s1, s2)
    assert s1[-5:].mean() > s1[:15].mean()


def test_novelty_handles_nan_inf_and_missing_columns():
    rng = np.random.default_rng(3)
    train = _normal(rng, 50)
    train.iloc[0, 0] = np.nan
    train.iloc[1, 1] = np.inf
    det = train_novelty_detector(train, method="isolation_forest",
                                 params={"n_estimators": 40})
    val = _normal(rng, 5)
    val.iloc[0, 0] = -np.inf
    scores = score_novelty(det, val)
    assert np.isfinite(scores).all()

    with pytest.raises(ValueError):
        score_novelty(det, val.drop(columns=[train.columns[0]]))
