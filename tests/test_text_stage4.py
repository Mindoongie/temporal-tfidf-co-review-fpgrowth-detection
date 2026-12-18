"""Unit & anti-leakage tests for TV3 (lanh) Stage 4 content error analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from text_pipeline.error_analysis import (
    build_error_analysis_frame,
    compute_causal_same_product_max_cosine,
    compute_causal_test_lsh_signals,
    compute_slice_metrics_by_text_properties,
    extract_error_case_studies,
    summarize_error_taxonomy,
)
from text_pipeline.lsh_similarity import LshConfig
from text_pipeline.text_tuning import prepare_dual_corpus_for_tuning


def _sample_hist_and_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    hist = pd.DataFrame(
        [
            {
                "review_id": "h1",
                "user_id": "u1",
                "product_id": "p1",
                "timestamp": "2024-01-03",
                "rating": 5,
                "text": "Love this place! Best pasta ever, highly recommend great food and great service!",
                "label": 0,
            },
            {
                "review_id": "h2",
                "user_id": "u2",
                "product_id": "p1",
                "timestamp": "2024-01-04",
                "rating": 5,
                "text": "Amazing handmade ravioli fresh basil sauce authentic Italian dinner spot.",
                "label": 1,
            },
        ]
    )
    test = pd.DataFrame(
        [
            # Week 1 (2024-01-08 -> cutoff 2024-01-14): FP genuine using common template similar to h1
            {
                "review_id": "t1",
                "user_id": "u3",
                "product_id": "p1",
                "timestamp": "2024-01-09",
                "rating": 5,
                "text": "Love this place! Best pasta ever, highly recommend great food!",
                "label": 0,
            },
            # Week 1: FN filtered unique wording (no copy) with negation
            {
                "review_id": "t2",
                "user_id": "u4",
                "product_id": "p1",
                "timestamp": "2024-01-10",
                "rating": 4,
                "text": "Parking outside was not convenient however the courtyard ambience felt relaxing for a quiet evening meal.",
                "label": 1,
            },
            # Week 1: FN very short filtered review (< 15 words)
            {
                "review_id": "t3",
                "user_id": "u5",
                "product_id": "p2",
                "timestamp": "2024-01-11",
                "rating": 5,
                "text": "Good food nice staff.",
                "label": 1,
            },
            # Week 2 (2024-01-16 -> cutoff 2024-01-21): TP near-duplicate of h2
            {
                "review_id": "t4",
                "user_id": "u6",
                "product_id": "p1",
                "timestamp": "2024-01-16",
                "rating": 5,
                "text": "Amazing handmade ravioli fresh basil sauce authentic Italian dinner spot!",
                "label": 1,
            },
            # Week 2: TN genuine long review
            {
                "review_id": "t5",
                "user_id": "u7",
                "product_id": "p2",
                "timestamp": "2024-01-17",
                "rating": 3,
                "text": "We stopped by on Wednesday night and did not wait long; portions were moderate and prices reasonable.",
                "label": 0,
            },
        ]
    )
    return prepare_dual_corpus_for_tuning(hist), prepare_dual_corpus_for_tuning(test)


def test_causal_same_product_cosine_is_future_invariant() -> None:
    hist, test = _sample_hist_and_test()
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=False, token_pattern=r"(?u)\b\w+\b")
    vec.fit(hist["text_clean"].tolist())

    sim_full = compute_causal_same_product_max_cosine(hist, test, vectorizer=vec, freq="W")
    # Truncate Week 2 (t4, t5) and re-run; Week 1 rows (t1, t2, t3) MUST be identical!
    sim_trunc = compute_causal_same_product_max_cosine(hist, test.iloc[:3], vectorizer=vec, freq="W")

    pd.testing.assert_frame_equal(
        sim_full.iloc[:3].reset_index(drop=True),
        sim_trunc.reset_index(drop=True),
    )

    # Even if a FUTURE Week-2 review is an exact copy of t2, t2's causal similarity MUST NOT change!
    test_with_future_copy = pd.concat(
        [
            test,
            prepare_dual_corpus_for_tuning(
                pd.DataFrame(
                    [
                        {
                            "review_id": "t_future",
                            "user_id": "u99",
                            "product_id": "p1",
                            "timestamp": "2024-01-25",
                            "rating": 4,
                            "text": test.loc[1, "text_raw"],
                            "label": 1,
                        }
                    ]
                )
            ),
        ],
        ignore_index=True,
    )
    sim_future = compute_causal_same_product_max_cosine(hist, test_with_future_copy, vectorizer=vec, freq="W")
    t2_before = sim_full.set_index("review_id").loc["t2", "max_cos_same_prod_diff_user"]
    t2_after = sim_future.set_index("review_id").loc["t2", "max_cos_same_prod_diff_user"]
    assert np.isclose(t2_before, t2_after, atol=1e-7)


def test_error_taxonomy_slices_and_cases_conservation() -> None:
    hist, test = _sample_hist_and_test()
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=False, token_pattern=r"(?u)\b\w+\b")
    vec.fit(hist["text_clean"].tolist())

    sim_df = compute_causal_same_product_max_cosine(hist, test, vectorizer=vec, freq="W")
    lsh_cfg = LshConfig(shingle_type="word", shingle_size=3, min_shingles=3, num_perm=128, num_bands=32, jaccard_threshold=0.5)
    lsh_sig_df, pairs_df, _ = compute_causal_test_lsh_signals(hist, test, lsh_config=lsh_cfg, vectorizer=vec, freq="W")

    # t4 is exact near-dup of h2 -> must appear causally in lsh_sig_df & pairs_df
    assert lsh_sig_df.set_index("review_id").loc["t4", "lsh_has_near_dup_diff_user"] == 1
    assert not pairs_df.empty

    # Frozen probabilities producing: t1=FP, t2=FN, t3=FN, t4=TP, t5=TN at threshold=0.5
    probs = [0.85, 0.20, 0.30, 0.92, 0.10]
    eval_df = build_error_analysis_frame(test, y_prob=probs, threshold=0.5, sim_df=sim_df, lsh_sig_df=lsh_sig_df)
    outcome_df, tax_df = summarize_error_taxonomy(eval_df, short_word_cutoff=25, very_short_word_cutoff=15, high_sim_cosine=0.35)

    counts = dict(zip(outcome_df["outcome"], outcome_df["count"]))
    assert counts == {"TP": 1, "FN": 2, "FP": 1, "TN": 1}
    assert sum(counts.values()) == len(test)

    tax_idx = tax_df.set_index("category")
    assert tax_idx.loc["fn_very_short_lt15", "count"] == 1  # t3
    assert tax_idx.loc["fn_no_copy_unique_wording", "count"] == 2  # t2 & t3
    assert tax_idx.loc["fp_template_or_high_sim", "count"] == 1  # t1

    slices_df = compute_slice_metrics_by_text_properties(eval_df, model_name="unit_model")
    len_sum = slices_df[slices_df["slice_dim"] == "length"]["n_reviews"].sum()
    assert len_sum == len(test)

    cases_df = extract_error_case_studies(eval_df, n_per_category=3)
    assert not cases_df.empty
    assert "FP_genuine_template_or_high_sim" in set(cases_df["case_category"])
    assert "FN_very_short_review" in set(cases_df["case_category"])


def test_surface_uppercase_and_digit_ratios_bounded_ascii_and_unicode() -> None:
    df = pd.DataFrame(
        [
            {"review_id": "a1", "user_id": "u1", "product_id": "p1", "timestamp": "2024-01-01", "text": "Great FOOD 100%!"},
            {"review_id": "a2", "user_id": "u2", "product_id": "p1", "timestamp": "2024-01-01", "text": "Great FOOD 100%! café"},
        ]
    )
    out = prepare_dual_corpus_for_tuning(df)
    assert (out["text_uppercase_ratio"] >= 0.0).all()
    assert (out["text_uppercase_ratio"] <= 1.0).all()
    assert (out["text_digit_ratio"] >= 0.0).all()
    assert (out["text_digit_ratio"] <= 1.0).all()
    # "Great FOOD 100%!": 9 alpha ('GreatFOOD'), 5 upper ('GFOOD'), 3 digits ('100'), 16 chars
    assert np.isclose(out.loc[0, "text_uppercase_ratio"], 5 / 9, atol=1e-6)
    assert np.isclose(out.loc[0, "text_digit_ratio"], 3 / 16, atol=1e-6)
