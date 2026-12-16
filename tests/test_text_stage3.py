"""Unit and anti-leakage tests for TV3 (lanh) Stage 3: MinHash/LSH, LSH Audit, GCS, and Val Text Tuning."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from drm.leakcheck import check_feature_table, check_future_invariance, check_label_invariance
from text_pipeline.lsh_audit import (
    audit_lsh_configs,
    compute_exact_all_pairs_jaccard,
    select_audit_sample,
)
from text_pipeline.lsh_similarity import (
    LshConfig,
    OFFICIAL_GCS_COLUMNS,
    build_shingle_sets,
    compute_minhash_signatures,
    compute_official_gcs_features,
    exact_jaccard,
    find_near_duplicate_pairs_lsh,
)
from text_pipeline.text_tuning import (
    TextRepresentationSpec,
    evaluate_text_representation_grid,
    fit_transform_text_spec,
    prepare_dual_corpus_for_tuning,
)


def _make_near_dup_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "review_id": "r1",
                "user_id": "u1",
                "product_id": "p1",
                "timestamp": "2024-01-02",
                "rating": 5,
                "text": "Amazing pasta and super friendly staff best Italian restaurant in town highly recommend this place!",
                "split": "train",
                "label": 1,
            },
            {
                "review_id": "r2",
                "user_id": "u2",
                "product_id": "p1",
                "timestamp": "2024-01-03",
                "rating": 5,
                "text": "Amazing pasta and super friendly staff best Italian restaurant in town highly recommend it!",
                "split": "train",
                "label": 1,
            },
            {
                "review_id": "r3",
                "user_id": "u1",
                "product_id": "p2",
                "timestamp": "2024-01-04",
                "rating": 5,
                "text": "Amazing pasta and super friendly staff best Italian restaurant in town highly recommend this place!",
                "split": "train",
                "label": 1,
            },
            {
                "review_id": "r4",
                "user_id": "u3",
                "product_id": "p1",
                "timestamp": "2024-01-05",
                "rating": 2,
                "text": "Terrible wait time, cold soup, would not return even for free parking outside.",
                "split": "train",
                "label": 0,
            },
            {
                "review_id": "r5",
                "user_id": "u4",
                "product_id": "p2",
                "timestamp": "2024-01-06",
                "rating": 4,
                "text": "Quiet cafe with fresh espresso and warm croissants every Sunday morning.",
                "split": "train",
                "label": 0,
            },
        ]
    )


def test_lsh_detects_near_duplicates_and_is_deterministic() -> None:
    df = _make_near_dup_df()
    cfg = LshConfig(
        shingle_type="word",
        shingle_size=3,
        min_shingles=3,
        num_perm=128,
        num_bands=32,
        jaccard_threshold=0.5,
        random_state=42,
    )
    pairs1, summary1 = find_near_duplicate_pairs_lsh(df, config=cfg)
    pairs2, summary2 = find_near_duplicate_pairs_lsh(df, config=cfg)

    pd.testing.assert_frame_equal(pairs1, pairs2)
    assert summary1["n_candidates"] == summary2["n_candidates"]

    found = {tuple(sorted((r.review_id_1, r.review_id_2))) for r in pairs1.itertuples()}
    assert ("r1", "r2") in found
    assert ("r1", "r3") in found
    assert ("r2", "r3") in found
    assert ("r1", "r4") not in found
    assert ("r4", "r5") not in found
    assert (pairs1["exact_jaccard"] >= 0.5).all()
    assert (pairs1["exact_tfidf_cosine"] > 0.5).all()

    # Check different_user_only & same_product_only filter
    cfg_filtered = LshConfig(
        shingle_type="word",
        shingle_size=3,
        min_shingles=3,
        num_perm=128,
        num_bands=32,
        jaccard_threshold=0.5,
        different_user_only=True,
        same_product_only=True,
        random_state=42,
    )
    pairs_f, _ = find_near_duplicate_pairs_lsh(df, config=cfg_filtered)
    found_f = {tuple(sorted((r.review_id_1, r.review_id_2))) for r in pairs_f.itertuples()}
    assert found_f == {("r1", "r2")}


def test_exact_all_pairs_matches_bruteforce_and_audit_metrics_consistent() -> None:
    df = prepare_dual_corpus_for_tuning(_make_near_dup_df())
    shingle_sets, _ = build_shingle_sets(
        df["text_clean"].tolist(), shingle_type="word", shingle_size=3, min_shingles=3
    )
    exact_pairs, _ = compute_exact_all_pairs_jaccard(shingle_sets, min_threshold=0.1)

    # Brute-force ground truth check
    bf_pairs = {}
    for i in range(len(shingle_sets)):
        for j in range(i + 1, len(shingle_sets)):
            sim = exact_jaccard(shingle_sets[i], shingle_sets[j])
            if sim >= 0.1:
                bf_pairs[(i, j)] = sim

    assert set(exact_pairs.keys()) == set(bf_pairs.keys())
    for pair, val in bf_pairs.items():
        assert np.isclose(exact_pairs[pair], val, atol=1e-6)

    cfgs = [
        LshConfig(shingle_type="word", shingle_size=3, min_shingles=3, num_perm=128, num_bands=32),
        LshConfig(shingle_type="word", shingle_size=3, min_shingles=3, num_perm=128, num_bands=16),
    ]
    audit_df, scurve_df, _ = audit_lsh_configs(df, configs=cfgs, thresholds=(0.4, 0.6))
    assert len(audit_df) == 4
    assert (audit_df["fp_after_rescore"] == 0).all()
    assert ((audit_df["tp_after_rescore"] + audit_df["missed_fn"]) == audit_df["exact_true_pairs"]).all()
    assert (
        (audit_df["candidate_fp_before_rescore"] + audit_df["tp_after_rescore"])
        == audit_df["lsh_candidates"]
    ).all()
    non_empty_tp = audit_df[audit_df["tp_after_rescore"] > 0]
    assert np.allclose(non_empty_tp["precision_after_rescore"], 1.0)
    assert not scurve_df.empty


def test_audit_sample_rejects_non_train_and_drops_labels() -> None:
    df = _make_near_dup_df()
    df.loc[4, "split"] = "val"
    with pytest.raises(ValueError, match="Anti-leakage violation"):
        select_audit_sample(df, sample_size=3)

    train_only = df[df["split"] == "train"].copy()
    samp = select_audit_sample(train_only, sample_size=3, strategy="product_cluster")
    assert "label" not in samp.columns
    assert len(samp) == 3


def test_official_gcs_passes_tv1_leakchecks() -> None:
    reviews = pd.DataFrame(
        [
            {"review_id": "r1", "user_id": "u1", "product_id": "p1", "timestamp": "2024-01-03", "rating": 5, "text": "great sushi fresh salmon very delicious roll", "label": 1},
            {"review_id": "r2", "user_id": "u2", "product_id": "p1", "timestamp": "2024-01-04", "rating": 5, "text": "great sushi fresh salmon very delicious roll", "label": 1},
            {"review_id": "r3", "user_id": "u3", "product_id": "p1", "timestamp": "2024-01-05", "rating": 3, "text": "decent noodles nothing extraordinary here", "label": 0},
            {"review_id": "r4", "user_id": "u1", "product_id": "p1", "timestamp": "2024-01-12", "rating": 5, "text": "came back again for great sushi fresh salmon", "label": 1},
            {"review_id": "r5", "user_id": "u2", "product_id": "p1", "timestamp": "2024-01-13", "rating": 5, "text": "came back again for great sushi fresh salmon", "label": 1},
        ]
    )
    versions = [
        {
            "group_id": "g1",
            "user_ids": ["u1", "u2"],
            "product_ids": ["p1"],
            "mined_through": "2024-01-07",
            "support": 2,
        }
    ]

    def gcs_stage(df: pd.DataFrame) -> pd.DataFrame:
        max_cutoff = pd.to_datetime(df["timestamp"]).dt.to_period("W").dt.end_time.dt.normalize().max()
        valid_vs = [v for v in versions if pd.Timestamp(v["mined_through"]) <= max_cutoff]
        return compute_official_gcs_features(df, valid_vs, freq="W")

    feats = gcs_stage(reviews)
    assert list(feats.columns) == ["review_id"] + OFFICIAL_GCS_COLUMNS
    # u3 (r3) has no group evidence
    r3_row = feats[feats["review_id"] == "r3"].iloc[0]
    assert r3_row["gcs_has_group"] == 0.0
    assert r3_row["gcs_max_group_sim"] == 0.0
    # u1/u2 (r1, r2) are identical copies inside group g1
    r1_row = feats[feats["review_id"] == "r1"].iloc[0]
    assert r1_row["gcs_has_group"] == 1.0
    assert r1_row["gcs_max_sim_to_members"] > 0.99
    assert r1_row["gcs_max_jaccard_to_members"] > 0.99

    # TV1's 3-layer anti-leakage verification
    check_feature_table(feats, reviews, name="official_gcs", require_all=True)
    check_future_invariance(
        gcs_stage, reviews, cutoffs=[pd.Timestamp("2024-01-07")], name="official_gcs", full=feats
    )
    check_label_invariance(gcs_stage, reviews, name="official_gcs", full=feats)


def test_text_tuning_anti_leakage_and_representations() -> None:
    rows = []
    for i in range(40):
        is_fake = i % 2
        text = (
            f"Best amazing restaurant ever love this food number {i % 5}!!!"
            if is_fake
            else f"Food was not good did not enjoy service slow wait {i % 7}."
        )
        rows.append(
            {
                "review_id": f"tr_{i}",
                "user_id": f"u_{i}",
                "product_id": f"p_{i % 4}",
                "timestamp": f"2024-01-{(i % 20) + 1:02d}",
                "rating": 5 if is_fake else 2,
                "text": text,
                "split": "train",
                "label": is_fake,
            }
        )
    for i in range(16):
        is_fake = i % 2
        text = (
            f"Best amazing restaurant ever love this food {i}"
            if is_fake
            else f"Service was not good did not like slow wait {i}"
        )
        rows.append(
            {
                "review_id": f"va_{i}",
                "user_id": f"uv_{i}",
                "product_id": f"p_{i % 4}",
                "timestamp": f"2024-02-{(i % 10) + 1:02d}",
                "rating": 5 if is_fake else 2,
                "text": text,
                "split": "val",
                "label": is_fake,
            }
        )

    full = prepare_dual_corpus_for_tuning(pd.DataFrame(rows))
    train_df = full[full["split"] == "train"].reset_index(drop=True)
    val_df = full[full["split"] == "val"].reset_index(drop=True)

    # Anti-leakage: reject test rows in val_df
    bad_val = val_df.copy()
    bad_val.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="Anti-leakage violation"):
        fit_transform_text_spec(train_df, bad_val, TextRepresentationSpec("t1", min_df=1))

    # Anti-leakage: mutating val text must NOT alter Train matrix X_tr
    spec = TextRepresentationSpec("w12_surf", min_df=1, max_features=200, include_surface_features=True)
    X_tr_a, _, _ = fit_transform_text_spec(train_df, val_df, spec)
    val_mut = val_df.copy()
    val_mut["text_clean"] = "completely different unseen validation words zzzzz"
    X_tr_b, _, _ = fit_transform_text_spec(train_df, val_mut, spec)
    assert np.allclose(X_tr_a.toarray(), X_tr_b.toarray())

    # End-to-end tuning across word, char_wb, hybrid, no_negation, and SVD
    specs = [
        TextRepresentationSpec("word_1_2", min_df=1, max_features=200, ngram_range=(1, 2)),
        TextRepresentationSpec("char_3_5", analyzer="char_wb", min_df=1, max_features=200, char_ngram_range=(3, 5)),
        TextRepresentationSpec("hybrid", analyzer="hybrid", min_df=1, max_features=100, char_max_features=100),
        TextRepresentationSpec("no_neg", text_source="clean_no_negation", min_df=1, max_features=200),
        TextRepresentationSpec("svd4_surf", min_df=1, max_features=200, svd_components=4, include_surface_features=True),
    ]
    res = evaluate_text_representation_grid(train_df, val_df, specs=specs, k_values=(5, 10))
    assert len(res) == len(specs)
    assert res["average_precision"].notna().all()
    assert res["auc_roc"].notna().all()
