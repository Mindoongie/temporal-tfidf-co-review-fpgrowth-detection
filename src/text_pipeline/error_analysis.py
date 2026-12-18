"""Stage 4 (TV3): Causal Content Error Analysis on Frozen Final Test Predictions.

Analyzes linguistic and similarity-driven failure modes mandated in `chốt.md`:
  - False Negatives (filtered reviews missed):
      * Non-copy / unique wording (`lsh_has_near_dup == 0` and low same-product cosine)
      * Very short reviews (`text_word_count < 20`)
      * Balanced / negation-rich organic tone
      * Near-duplicate filtered reviews still missed
  - False Positives (recommended reviews falsely flagged):
      * Genuine reviews using common/similar phrasing (`lsh_has_near_dup == 1` or high same-product cosine / generic praise)
      * Short or exclamatory / high-uppercase genuine reviews
      * Cold-start / low-history genuine users (when B1 history is available)

Strict anti-leakage rules:
  - Never tunes thresholds or hyperparameters on Test (`tune_threshold=False`, uses Validation-frozen threshold).
  - Same-product cosine and LSH near-duplicate signals are strictly causal (`timestamp <= T_k(review)`, label-free).
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from .lsh_similarity import LshConfig, find_near_duplicate_pairs_lsh
from .preprocess import PreprocessConfig, build_dual_text_corpus

# Common generic praise / template cues often shared by both organic and fake reviews on Yelp.
_GENERIC_TEMPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:love|loved)\s+this\s+place\b", re.IGNORECASE),
    re.compile(r"\bbest\s+[a-z]+\s+(?:ever|in\s+(?:town|philly|philadelphia|the\s+city))\b", re.IGNORECASE),
    re.compile(r"\bhighly\s+recommend\b", re.IGNORECASE),
    re.compile(r"\bgreat\s+(?:food|service|place|atmosphere)\b", re.IGNORECASE),
    re.compile(r"\bwill\s+(?:definitely\s+)?(?:be\s+back|come\s+back|return)\b", re.IGNORECASE),
    re.compile(r"\bawesome\s+(?:food|service|place)\b", re.IGNORECASE),
    re.compile(r"\bdelicious\b", re.IGNORECASE),
)

LENGTH_BINS: tuple[tuple[str, int, int | None], ...] = (
    ("<15 words", 0, 15),
    ("15-49 words", 15, 50),
    ("50-149 words", 50, 150),
    ("150+ words", 150, None),
)


def _period_end_naive(timestamps: pd.Series, freq: str = "W") -> pd.Series:
    ts = pd.to_datetime(timestamps).dt.tz_localize(None)
    return ts.dt.to_period(freq).dt.end_time.dt.normalize()


def count_generic_template_hits(text_clean: str) -> int:
    if not text_clean:
        return 0
    return sum(1 for pat in _GENERIC_TEMPLATE_PATTERNS if pat.search(text_clean) is not None)


def compute_causal_same_product_max_cosine(
    observed_df: pd.DataFrame,
    target_df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    freq: str = "W",
    high_sim_threshold: float = 0.35,
) -> pd.DataFrame:
    """
    For each review r in `target_df` belonging to weekly batch T_k, compute exact TF-IDF cosine
    against all OTHER reviews on the same `product_id` observed at `timestamp <= T_k`.

    Uses strictly label-free texts and a Train-frozen `vectorizer`.
    Returns DataFrame keyed by `review_id` with:
      - `max_cos_same_prod_any`
      - `max_cos_same_prod_diff_user`
      - `mean_top3_cos_same_prod_diff_user`
      - `n_high_sim_same_prod_diff_user` (count of other-user reviews on same product with cosine >= high_sim_threshold)
      - `n_observed_same_prod`
    """
    cols = ["review_id", "user_id", "product_id", "timestamp", "text_clean"]
    hist_part = observed_df[cols].copy()
    targ_part = target_df[cols].copy()

    # Combine without duplicate review_ids so target rows are indexed once.
    target_ids = set(targ_part["review_id"].astype(str))
    hist_only = hist_part[~hist_part["review_id"].astype(str).isin(target_ids)]
    combined = pd.concat([hist_only, targ_part], ignore_index=True)
    combined["review_id"] = combined["review_id"].astype(str)
    combined["user_id"] = combined["user_id"].astype(str)
    combined["product_id"] = combined["product_id"].astype(str)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"]).dt.tz_localize(None)
    combined["cutoff"] = _period_end_naive(combined["timestamp"], freq=freq)

    X_all = vectorizer.transform(combined["text_clean"].fillna("").astype(str).tolist()).tocsr()
    target_mask = combined["review_id"].isin(target_ids).to_numpy()

    out_rows: dict[str, dict[str, float | int]] = {}

    for pid, grp in combined.groupby("product_id", sort=False):
        idx = grp.index.to_numpy()
        local_target_pos = np.flatnonzero(target_mask[idx])
        if local_target_pos.size == 0:
            continue

        ts_vals = grp["timestamp"].to_numpy()
        cut_vals = grp["cutoff"].to_numpy()
        u_vals = grp["user_id"].to_numpy()
        rid_vals = grp["review_id"].to_numpy()

        X_prod = X_all[idx]
        X_targ = X_prod[local_target_pos]
        # (n_target_in_prod, n_all_in_prod) exact cosine dot product
        sim_mat = (X_targ @ X_prod.T).toarray()

        for row_k, pos in enumerate(local_target_pos):
            rid = str(rid_vals[pos])
            t_cut = cut_vals[pos]
            u_self = u_vals[pos]

            # Strictly causal: only other reviews on same product with timestamp <= T_k
            obs_mask = ts_vals <= t_cut
            obs_mask[pos] = False
            n_obs = int(obs_mask.sum())

            if n_obs == 0:
                out_rows[rid] = {
                    "max_cos_same_prod_any": 0.0,
                    "max_cos_same_prod_diff_user": 0.0,
                    "mean_top3_cos_same_prod_diff_user": 0.0,
                    "n_high_sim_same_prod_diff_user": 0,
                    "n_observed_same_prod": 0,
                }
                continue

            sims_row = sim_mat[row_k]
            max_any = float(sims_row[obs_mask].max())

            diff_u_mask = obs_mask & (u_vals != u_self)
            if diff_u_mask.any():
                du_sims = sims_row[diff_u_mask]
                max_du = float(du_sims.max())
                k_top = min(3, du_sims.size)
                top_vals = np.partition(du_sims, -k_top)[-k_top:]
                mean_top3 = float(top_vals.mean())
                n_high = int((du_sims >= high_sim_threshold).sum())
            else:
                max_du = 0.0
                mean_top3 = 0.0
                n_high = 0

            out_rows[rid] = {
                "max_cos_same_prod_any": max_any,
                "max_cos_same_prod_diff_user": max_du,
                "mean_top3_cos_same_prod_diff_user": mean_top3,
                "n_high_sim_same_prod_diff_user": n_high,
                "n_observed_same_prod": n_obs,
            }

    ordered_ids = target_df["review_id"].astype(str).tolist()
    result = pd.DataFrame(
        [{"review_id": rid, **out_rows[rid]} for rid in ordered_ids]
    )
    return result


def compute_causal_test_lsh_signals(
    observed_df: pd.DataFrame,
    target_df: pd.DataFrame,
    lsh_config: LshConfig,
    vectorizer: TfidfVectorizer,
    freq: str = "W",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Run frozen MinHash + LSH + Exact Rescoring across all observed reviews (label-free),
    then retain ONLY causal matches for each target review r where `timestamp(other) <= T_k(r)`.

    Returns:
      - target_signals_df: per-target-review LSH match flags & max Jaccard/Cosine
      - target_pairs_df: deduplicated causal near-duplicate pairs involving >= 1 target review
      - lsh_summary: diagnostics from LSH run
    """
    cols = ["review_id", "user_id", "product_id", "timestamp", "text_raw", "text_clean"]
    target_ids = set(target_df["review_id"].astype(str))
    hist_only = observed_df[~observed_df["review_id"].astype(str).isin(target_ids)][cols]
    combined = pd.concat([hist_only, target_df[cols]], ignore_index=True)
    combined["review_id"] = combined["review_id"].astype(str)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"]).dt.tz_localize(None)
    combined["cutoff"] = _period_end_naive(combined["timestamp"], freq=freq)

    pairs_all, lsh_summary = find_near_duplicate_pairs_lsh(
        combined, config=lsh_config, tfidf_vectorizer=vectorizer
    )

    ts_map = dict(zip(combined["review_id"], combined["timestamp"]))
    cut_map = dict(zip(combined["review_id"], combined["cutoff"]))
    txt_map = dict(
        zip(
            combined["review_id"],
            combined["text_raw"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.slice(0, 120),
        )
    )

    per_target: dict[str, dict[str, float | int]] = {
        rid: {
            "lsh_has_near_dup_any": 0,
            "lsh_has_near_dup_diff_user": 0,
            "lsh_max_jaccard_any": 0.0,
            "lsh_max_jaccard_diff_user": 0.0,
            "lsh_max_cosine_any": 0.0,
            "lsh_near_dup_count": 0,
        }
        for rid in target_df["review_id"].astype(str).tolist()
    }

    target_pair_rows: list[dict[str, Any]] = []
    for row in pairs_all.itertuples(index=False):
        r1, r2 = str(row.review_id_1), str(row.review_id_2)
        in1, in2 = r1 in target_ids, r2 in target_ids
        if not (in1 or in2):
            continue

        t1, t2 = ts_map[r1], ts_map[r2]
        c1, c2 = cut_map[r1], cut_map[r2]
        jacc = float(row.exact_jaccard)
        cos = float(row.exact_tfidf_cosine)
        same_u = int(row.same_user)

        causal_keep = False
        if in1 and t2 <= c1:
            causal_keep = True
            st = per_target[r1]
            st["lsh_has_near_dup_any"] = 1
            st["lsh_near_dup_count"] = int(st["lsh_near_dup_count"]) + 1
            st["lsh_max_jaccard_any"] = max(float(st["lsh_max_jaccard_any"]), jacc)
            st["lsh_max_cosine_any"] = max(float(st["lsh_max_cosine_any"]), cos)
            if same_u == 0:
                st["lsh_has_near_dup_diff_user"] = 1
                st["lsh_max_jaccard_diff_user"] = max(float(st["lsh_max_jaccard_diff_user"]), jacc)

        if in2 and t1 <= c2:
            causal_keep = True
            st = per_target[r2]
            st["lsh_has_near_dup_any"] = 1
            st["lsh_near_dup_count"] = int(st["lsh_near_dup_count"]) + 1
            st["lsh_max_jaccard_any"] = max(float(st["lsh_max_jaccard_any"]), jacc)
            st["lsh_max_cosine_any"] = max(float(st["lsh_max_cosine_any"]), cos)
            if same_u == 0:
                st["lsh_has_near_dup_diff_user"] = 1
                st["lsh_max_jaccard_diff_user"] = max(float(st["lsh_max_jaccard_diff_user"]), jacc)

        if causal_keep:
            target_pair_rows.append(
                {
                    "review_id_1": r1,
                    "review_id_2": r2,
                    "in_test_1": int(in1),
                    "in_test_2": int(in2),
                    "user_id_1": str(row.user_id_1),
                    "user_id_2": str(row.user_id_2),
                    "product_id_1": str(row.product_id_1),
                    "product_id_2": str(row.product_id_2),
                    "same_user": same_u,
                    "same_product": int(row.same_product),
                    "exact_jaccard": jacc,
                    "exact_tfidf_cosine": cos,
                    "timestamp_1": t1.strftime("%Y-%m-%d"),
                    "timestamp_2": t2.strftime("%Y-%m-%d"),
                    "text_preview_1": txt_map[r1],
                    "text_preview_2": txt_map[r2],
                }
            )

    signals_df = pd.DataFrame(
        [{"review_id": rid, **per_target[rid]} for rid in target_df["review_id"].astype(str).tolist()]
    )
    pair_cols = [
        "review_id_1", "review_id_2", "in_test_1", "in_test_2",
        "user_id_1", "user_id_2", "product_id_1", "product_id_2",
        "same_user", "same_product", "exact_jaccard", "exact_tfidf_cosine",
        "timestamp_1", "timestamp_2", "text_preview_1", "text_preview_2",
    ]
    target_pairs_df = pd.DataFrame(target_pair_rows, columns=pair_cols)
    if not target_pairs_df.empty:
        target_pairs_df = target_pairs_df.sort_values(
            ["exact_jaccard", "exact_tfidf_cosine"], ascending=[False, False]
        ).reset_index(drop=True)
    return signals_df, target_pairs_df, lsh_summary


def build_error_analysis_frame(
    test_dual_df: pd.DataFrame,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float,
    sim_df: pd.DataFrame,
    lsh_sig_df: pd.DataFrame,
    extra_cols_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble per-review Test diagnostic DataFrame with confusion buckets and linguistic flags."""
    df = test_dual_df.copy().reset_index(drop=True)
    df["review_id"] = df["review_id"].astype(str)
    df["y_true"] = df["label"].astype(int).to_numpy()
    df["y_prob"] = np.asarray(y_prob, dtype=float)
    df["y_pred"] = (df["y_prob"] >= float(threshold)).astype(int)
    df["threshold_used"] = float(threshold)

    df = df.merge(sim_df, on="review_id", how="left", validate="one_to_one")
    df = df.merge(lsh_sig_df, on="review_id", how="left", validate="one_to_one")
    if extra_cols_df is not None and not extra_cols_df.empty:
        add_cols = [c for c in extra_cols_df.columns if c == "review_id" or c not in df.columns]
        df = df.merge(extra_cols_df[add_cols], on="review_id", how="left", validate="one_to_one")

    df["generic_template_hits"] = [
        count_generic_template_hits(t) for t in df["text_clean"].fillna("").astype(str).tolist()
    ]
    df["outcome"] = np.where(
        (df["y_true"] == 1) & (df["y_pred"] == 1),
        "TP",
        np.where(
            (df["y_true"] == 0) & (df["y_pred"] == 1),
            "FP",
            np.where((df["y_true"] == 1) & (df["y_pred"] == 0), "FN", "TN"),
        ),
    )
    return df


def summarize_error_taxonomy(
    eval_df: pd.DataFrame,
    short_word_cutoff: int = 25,
    very_short_word_cutoff: int = 15,
    high_sim_cosine: float = 0.35,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Produce:
      1) `outcome_summary_df`: profile of TP / FP / FN / TN across linguistic & similarity features
      2) `taxonomy_df`: exact counts & shares of FN and FP content error modes requested in `chốt.md`
    """
    n_total = len(eval_df)
    outcome_rows: list[dict[str, Any]] = []
    for bucket in ("TP", "FN", "FP", "TN"):
        sub = eval_df[eval_df["outcome"] == bucket]
        n = len(sub)
        outcome_rows.append(
            {
                "outcome": bucket,
                "count": int(n),
                "share_of_test": round(n / max(n_total, 1), 4),
                "mean_prob": round(float(sub["y_prob"].mean()), 4) if n else float("nan"),
                "median_words": round(float(sub["text_word_count"].median()), 1) if n else float("nan"),
                "mean_words": round(float(sub["text_word_count"].mean()), 1) if n else float("nan"),
                "pct_very_short_lt15": round(float((sub["text_word_count"] < very_short_word_cutoff).mean()), 4) if n else 0.0,
                "pct_short_lt25": round(float((sub["text_word_count"] < short_word_cutoff).mean()), 4) if n else 0.0,
                "pct_has_negation": round(float(sub["text_has_negation"].mean()), 4) if n else 0.0,
                "mean_exclamations": round(float(sub["text_exclamation_count"].mean()), 3) if n else 0.0,
                "mean_uppercase_ratio": round(float(sub["text_uppercase_ratio"].mean()), 4) if n else 0.0,
                "mean_max_cos_same_prod_diff_user": round(float(sub["max_cos_same_prod_diff_user"].mean()), 4) if n else 0.0,
                "pct_high_sim_cos_ge035": round(float((sub["max_cos_same_prod_diff_user"] >= high_sim_cosine).mean()), 4) if n else 0.0,
                "pct_lsh_near_dup": round(float((sub["lsh_has_near_dup_any"] > 0).mean()), 4) if n else 0.0,
                "pct_generic_template_ge2": round(float((sub["generic_template_hits"] >= 2).mean()), 4) if n else 0.0,
                "pct_extreme_rating_1_5": round(float(sub["rating"].isin([1, 5]).mean()), 4) if n else 0.0,
            }
        )
    outcome_summary_df = pd.DataFrame(outcome_rows)

    fn = eval_df[eval_df["outcome"] == "FN"]
    fp = eval_df[eval_df["outcome"] == "FP"]
    n_fn = len(fn)
    n_fp = len(fp)

    tax_rows: list[dict[str, Any]] = []

    def _add_tax(err_type: str, category: str, description: str, mask: pd.Series, base_df: pd.DataFrame) -> None:
        sub = base_df[mask]
        cnt = len(sub)
        denom = len(base_df)
        tax_rows.append(
            {
                "error_type": err_type,
                "category": category,
                "description": description,
                "count": int(cnt),
                "share_within_error_type": round(cnt / max(denom, 1), 4),
                "share_of_test": round(cnt / max(n_total, 1), 4),
                "mean_prob": round(float(sub["y_prob"].mean()), 4) if cnt else float("nan"),
                "median_words": round(float(sub["text_word_count"].median()), 1) if cnt else float("nan"),
                "mean_max_cos_diff_user": round(float(sub["max_cos_same_prod_diff_user"].mean()), 4) if cnt else float("nan"),
            }
        )

    # FN categories (filtered reviews missed by model)
    _add_tax(
        "FN",
        "fn_no_copy_unique_wording",
        f"Review bị lọc nhưng KHÔNG copy từ ngữ (không trùng LSH & max_cos khác user < {high_sim_cosine})",
        (fn["lsh_has_near_dup_any"] == 0) & (fn["max_cos_same_prod_diff_user"] < high_sim_cosine),
        fn,
    )
    _add_tax(
        "FN",
        "fn_very_short_lt15",
        f"Review bị lọc có câu quá ngắn (< {very_short_word_cutoff} từ sạch, thiếu ngữ cảnh n-gram)",
        fn["text_word_count"] < very_short_word_cutoff,
        fn,
    )
    _add_tax(
        "FN",
        "fn_short_lt25",
        f"Review bị lọc ngắn (< {short_word_cutoff} từ sạch)",
        fn["text_word_count"] < short_word_cutoff,
        fn,
    )
    _add_tax(
        "FN",
        "fn_long_organic_ge100",
        "Review bị lọc viết dài tự nhiên (>= 100 từ sạch, giống văn phong thật)",
        fn["text_word_count"] >= 100,
        fn,
    )
    _add_tax(
        "FN",
        "fn_negation_balanced",
        "Review bị lọc có chứa từ phủ định (ngụy trang giọng khách quan/cân bằng)",
        fn["text_has_negation"] == 1,
        fn,
    )
    _add_tax(
        "FN",
        "fn_high_sim_or_lsh_missed",
        f"Review bị lọc có tương đồng cao (trùng LSH hoặc max_cos khác user >= {high_sim_cosine}) nhưng vẫn bị sót",
        (fn["lsh_has_near_dup_any"] > 0) | (fn["max_cos_same_prod_diff_user"] >= high_sim_cosine),
        fn,
    )

    # FP categories (recommended genuine reviews falsely flagged)
    _add_tax(
        "FP",
        "fp_template_or_high_sim",
        f"Review hợp lệ dùng mẫu câu phổ biến / tương đồng cao (trùng LSH hoặc max_cos >= {high_sim_cosine} hoặc >= 2 cụm khen mẫu)",
        (fp["lsh_has_near_dup_any"] > 0)
        | (fp["max_cos_same_prod_diff_user"] >= high_sim_cosine)
        | (fp["generic_template_hits"] >= 2),
        fp,
    )
    _add_tax(
        "FP",
        "fp_high_sim_same_prod",
        f"Review hợp lệ có độ tương đồng nội dung cao với review khác cùng sản phẩm (max_cos >= {high_sim_cosine})",
        fp["max_cos_same_prod_diff_user"] >= high_sim_cosine,
        fp,
    )
    _add_tax(
        "FP",
        "fp_generic_praise_ge2",
        "Review hợp lệ dùng nhiều mẫu câu khen quen thuộc (>= 2 mẫu như 'love this place', 'highly recommend')",
        fp["generic_template_hits"] >= 2,
        fp,
    )
    _add_tax(
        "FP",
        "fp_very_short_lt15",
        f"Review hợp lệ quá ngắn (< {very_short_word_cutoff} từ sạch)",
        fp["text_word_count"] < very_short_word_cutoff,
        fp,
    )
    _add_tax(
        "FP",
        "fp_short_or_exclamatory",
        f"Review hợp lệ ngắn (< {short_word_cutoff} từ) hoặc cảm thán mạnh (>= 3 dấu '!' hoặc chữ hoa >= 15%)",
        (fp["text_word_count"] < short_word_cutoff)
        | (fp["text_exclamation_count"] >= 3)
        | (fp["text_uppercase_ratio"] >= 0.15),
        fp,
    )
    if "user_is_singleton" in fp.columns:
        _add_tax(
            "FP",
            "fp_cold_start_singleton",
            "Review hợp lệ thuộc tài khoản chỉ có 1 review tại mốc chấm (cold-start)",
            fp["user_is_singleton"] >= 0.5,
            fp,
        )

    taxonomy_df = pd.DataFrame(tax_rows)
    return outcome_summary_df, taxonomy_df


def compute_slice_metrics_by_text_properties(
    eval_df: pd.DataFrame,
    model_name: str,
) -> pd.DataFrame:
    """Compute AP, AUC, F1, Precision, Recall, FPR across review length, negation, and similarity slices."""
    slices: list[tuple[str, str, pd.Series]] = []
    for label, lo, hi in LENGTH_BINS:
        if hi is None:
            mask = eval_df["text_word_count"] >= lo
        else:
            mask = (eval_df["text_word_count"] >= lo) & (eval_df["text_word_count"] < hi)
        slices.append(("length", label, mask))

    slices.append(("negation", "no_negation", eval_df["text_has_negation"] == 0))
    slices.append(("negation", "has_negation", eval_df["text_has_negation"] == 1))

    slices.append(("similarity", "cos < 0.20 (unique)", eval_df["max_cos_same_prod_diff_user"] < 0.20))
    slices.append(
        (
            "similarity",
            "0.20 <= cos < 0.35",
            (eval_df["max_cos_same_prod_diff_user"] >= 0.20)
            & (eval_df["max_cos_same_prod_diff_user"] < 0.35),
        )
    )
    slices.append(("similarity", "cos >= 0.35 (high sim)", eval_df["max_cos_same_prod_diff_user"] >= 0.35))

    rows: list[dict[str, Any]] = []
    for dim, slice_label, mask in slices:
        sub = eval_df[mask]
        n = len(sub)
        if n == 0:
            continue
        yt = sub["y_true"].to_numpy()
        yp = sub["y_prob"].to_numpy()
        yd = sub["y_pred"].to_numpy()
        n_pos = int(yt.sum())
        n_neg = n - n_pos
        fp_cnt = int(((yt == 0) & (yd == 1)).sum())
        fn_cnt = int(((yt == 1) & (yd == 0)).sum())

        has_both = len(np.unique(yt)) == 2
        rows.append(
            {
                "model": model_name,
                "slice_dim": dim,
                "slice_label": slice_label,
                "n_reviews": int(n),
                "n_filtered": n_pos,
                "filtered_rate": round(n_pos / n, 4),
                "auc_roc": round(float(roc_auc_score(yt, yp)), 4) if has_both else float("nan"),
                "average_precision": round(float(average_precision_score(yt, yp)), 4) if has_both else float("nan"),
                "precision": round(float(precision_score(yt, yd, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, yd, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, yd, zero_division=0)), 4),
                "fpr": round(fp_cnt / max(n_neg, 1), 4),
                "fn_count": fn_cnt,
                "fp_count": fp_cnt,
            }
        )
    return pd.DataFrame(rows)


def extract_error_case_studies(
    eval_df: pd.DataFrame,
    n_per_category: int = 5,
    short_word_cutoff: int = 15,
    high_sim_cosine: float = 0.35,
) -> pd.DataFrame:
    """Select concrete, high-confidence FN/FP examples per error category for qualitative inspection."""
    fn = eval_df[eval_df["outcome"] == "FN"]
    fp = eval_df[eval_df["outcome"] == "FP"]

    selections: list[tuple[str, pd.DataFrame, bool]] = [
        # (category, filtered_subset, sort_prob_ascending)
        (
            "FN_no_copy_unique_wording",
            fn[(fn["lsh_has_near_dup_any"] == 0) & (fn["max_cos_same_prod_diff_user"] < high_sim_cosine) & (fn["text_word_count"] >= 50)],
            True,  # lowest prob = hardest missed filtered review
        ),
        (
            "FN_very_short_review",
            fn[fn["text_word_count"] < short_word_cutoff],
            True,
        ),
        (
            "FN_high_sim_or_lsh_missed",
            fn[(fn["lsh_has_near_dup_any"] > 0) | (fn["max_cos_same_prod_diff_user"] >= high_sim_cosine)],
            True,
        ),
        (
            "FP_genuine_template_or_high_sim",
            fp[(fp["lsh_has_near_dup_any"] > 0) | (fp["max_cos_same_prod_diff_user"] >= high_sim_cosine) | (fp["generic_template_hits"] >= 2)],
            False,  # highest prob = strongest false alarm
        ),
        (
            "FP_genuine_short_or_exclamatory",
            fp[(fp["text_word_count"] < short_word_cutoff) | (fp["text_exclamation_count"] >= 3)],
            False,
        ),
    ]

    keep_cols = [
        "review_id", "user_id", "product_id", "timestamp", "rating",
        "y_true", "y_pred", "y_prob", "text_word_count", "text_has_negation",
        "text_exclamation_count", "text_uppercase_ratio",
        "max_cos_same_prod_diff_user", "lsh_max_jaccard_any", "generic_template_hits",
    ]
    rows: list[dict[str, Any]] = []
    for cat, sub, asc in selections:
        if sub.empty:
            continue
        top = sub.sort_values("y_prob", ascending=asc).head(n_per_category)
        for rec in top.itertuples(index=False):
            d = {c: getattr(rec, c) for c in keep_cols if hasattr(rec, c)}
            if isinstance(d.get("timestamp"), pd.Timestamp):
                d["timestamp"] = d["timestamp"].strftime("%Y-%m-%d")
            d["y_prob"] = round(float(d["y_prob"]), 4)
            d["text_uppercase_ratio"] = round(float(d["text_uppercase_ratio"]), 4)
            d["max_cos_same_prod_diff_user"] = round(float(d["max_cos_same_prod_diff_user"]), 4)
            d["lsh_max_jaccard_any"] = round(float(d["lsh_max_jaccard_any"]), 4)
            raw_txt = str(getattr(rec, "text_raw", ""))
            d["text_excerpt"] = re.sub(r"\s+", " ", raw_txt).strip()[:220]
            rows.append({"case_category": cat, **d})

    return pd.DataFrame(rows)
