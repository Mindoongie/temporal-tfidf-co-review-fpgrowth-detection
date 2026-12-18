"""Run TV3 (lanh) Stage 4: Single-Shot Frozen Test Evaluation & Content Error Analysis.

Protocol (strictly aligned with chốt.md & TV5 benchmark protocol):
  1. Uses frozen Stage 3 hyperparameters (`configs/text_stage4.json`) — ZERO tuning on Test.
  2. Fits TF-IDF, surface scalers, B1 priors, and LogisticRegression strictly on Train (47,249).
  3. Freezes operating threshold `best_threshold` strictly on Validation (10,058).
  4. Evaluates ONCE on Test (10,106) with `tune_threshold=False` using causal history (Train + Val, unlabeled).
  5. Performs linguistic & near-duplicate Error Analysis on Test predictions:
       - False Negatives: non-copy filtered reviews, very short reviews, organic/negation-rich filtered reviews
       - False Positives: genuine reviews with common phrasing/templates or high same-product similarity,
         short/exclamatory genuine reviews, cold-start singletons
  6. Also supports plugging in TV1's official B3/B1 Test predictions via `--external-predictions`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.features.b1_features import (
    B0_FEATURE_NAMES,
    BEHAVIORAL_USER_FEATURES,
    PRODUCT_FEATURES,
    TIME_INTERACTION_FEATURES,
    B1FeatureExtractor,
)
from src.metrics import compute_all_metrics
from src.temporal_split import temporal_train_val_test_split, verify_no_leakage
from text_pipeline.error_analysis import (
    build_error_analysis_frame,
    compute_causal_same_product_max_cosine,
    compute_causal_test_lsh_signals,
    compute_slice_metrics_by_text_properties,
    extract_error_case_studies,
    summarize_error_taxonomy,
)
from text_pipeline.lsh_similarity import LshConfig
from text_pipeline.preprocess import PreprocessConfig
from text_pipeline.text_tuning import SURFACE_FEATURE_COLS, prepare_dual_corpus_for_tuning
from text_pipeline.tfidf_features import _sparse_row_stats


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _fit_frozen_text_pipeline(
    train_dual: pd.DataFrame,
    val_dual: pd.DataFrame,
    test_dual: pd.DataFrame,
    spec: dict,
) -> tuple[TfidfVectorizer, sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
    """Fit frozen word (1,2) 20k TF-IDF + 19 surface/TF-IDF summary scaler STRICTLY on Train."""
    vec = TfidfVectorizer(
        analyzer=str(spec["analyzer"]),
        ngram_range=tuple(spec["ngram_range"]),
        min_df=int(spec["min_df"]),
        max_df=float(spec["max_df"]),
        max_features=int(spec["max_features"]),
        sublinear_tf=bool(spec["sublinear_tf"]),
        norm="l2",
        stop_words=None,
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
    )
    X_tr_tfidf = vec.fit_transform(train_dual["text_clean"].fillna("").astype(str).tolist()).tocsr()
    X_va_tfidf = vec.transform(val_dual["text_clean"].fillna("").astype(str).tolist()).tocsr()
    X_te_tfidf = vec.transform(test_dual["text_clean"].fillna("").astype(str).tolist()).tocsr()

    if not spec.get("include_surface_features", True):
        return vec, X_tr_tfidf, X_va_tfidf, X_te_tfidf

    def _surf_arr(df: pd.DataFrame, X_sp: sparse.csr_matrix) -> np.ndarray:
        stats = _sparse_row_stats(X_sp)
        mat = pd.concat(
            [df[SURFACE_FEATURE_COLS].reset_index(drop=True), stats.reset_index(drop=True)],
            axis=1,
        ).to_numpy(dtype=np.float32)
        return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    S_tr = sparse.csr_matrix(scaler.fit_transform(_surf_arr(train_dual, X_tr_tfidf)))
    S_va = sparse.csr_matrix(scaler.transform(_surf_arr(val_dual, X_va_tfidf)))
    S_te = sparse.csr_matrix(scaler.transform(_surf_arr(test_dual, X_te_tfidf)))

    return (
        vec,
        sparse.hstack([X_tr_tfidf, S_tr], format="csr"),
        sparse.hstack([X_va_tfidf, S_va], format="csr"),
        sparse.hstack([X_te_tfidf, S_te], format="csr"),
    )


def _train_val_test_lr(
    X_tr: sparse.csr_matrix,
    y_tr: np.ndarray,
    X_va: sparse.csr_matrix,
    y_va: np.ndarray,
    X_te: sparse.csr_matrix,
    y_te: np.ndarray,
    C: float,
    seed: int,
    k_values: list[int],
) -> tuple[np.ndarray, dict, dict]:
    """Fit on Train, freeze threshold on Validation, evaluate ONCE on Test (tune_threshold=False)."""
    clf = LogisticRegression(
        C=float(C),
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=int(seed),
    )
    clf.fit(X_tr, y_tr)
    p_va = clf.predict_proba(X_va)[:, 1]
    val_metrics = compute_all_metrics(y_va, p_va, k_values=k_values, tune_threshold=True)
    frozen_thresh = float(val_metrics["best_threshold"])

    # Single-shot Test evaluation using Validation-frozen threshold (NO threshold tuning on Test!)
    p_te = clf.predict_proba(X_te)[:, 1]
    test_metrics = compute_all_metrics(
        y_te, p_te, k_values=k_values, threshold=frozen_thresh, tune_threshold=False
    )
    return p_te, val_metrics, test_metrics


def run_stage4(
    config_path: Path,
    external_predictions: Path | None = None,
    external_threshold: float | None = None,
    external_model_name: str = "external_test_model",
) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("random_state", 42))
    k_values = [int(k) for k in cfg.get("k_values", [100, 500, 1000])]
    sp = cfg["split"]
    ea_cfg = cfg["error_analysis"]

    t0 = time.perf_counter()
    _log(f"1/6 Loading dataset: {cfg['input_path']}")
    df = pd.read_parquet(PROJECT_ROOT / cfg["input_path"])
    df["label"] = df["label"].astype(int)
    df["rating"] = df["rating"].astype(float)
    df["text"] = df["text"].astype(object).where(df["text"].notna(), "")

    _log("2/6 Applying TV5 chronological Train/Val/Test split + verify_no_leakage")
    train_df, val_df, test_df, split_info = temporal_train_val_test_split(
        df,
        train_ratio=sp["train_ratio"],
        val_ratio=sp["val_ratio"],
        test_ratio=sp["test_ratio"],
        snapshot_freq=sp["snapshot_freq"],
        align_boundary=sp["align_boundary"],
    )
    if not verify_no_leakage(train_df, val_df, test_df, strict_boundary=sp["align_boundary"]):
        raise RuntimeError("verify_no_leakage failed!")

    _log(f"  Train={len(train_df):,} | Val={len(val_df):,} | Test={len(test_df):,}")

    prep_cfg = PreprocessConfig()
    _log("3/6 Building dual-text corpus (text_raw + text_clean + surface features)")
    train_dual = prepare_dual_corpus_for_tuning(train_df, preprocess_config=prep_cfg)
    val_dual = prepare_dual_corpus_for_tuning(val_df, preprocess_config=prep_cfg)
    test_dual = prepare_dual_corpus_for_tuning(test_df, preprocess_config=prep_cfg)

    spec = cfg["frozen_text_spec"]
    _log(f"4/6 Fitting frozen text pipeline ({spec['name']}) strictly on Train")
    vec, X_tr_txt, X_va_txt, X_te_txt = _fit_frozen_text_pipeline(
        train_dual, val_dual, test_dual, spec
    )

    # Causal similarity & LSH near-duplicate diagnostics on Test (strictly label-free, <= T_k)
    _log("5/6 Computing causal same-product TF-IDF cosine & LSH near-duplicate signals on Test")
    hist_nolabel = pd.concat([train_dual, val_dual], ignore_index=True).drop(
        columns=[c for c in ("label", "label_raw") if c in train_dual.columns]
    )
    test_nolabel = test_dual.drop(columns=[c for c in ("label", "label_raw") if c in test_dual.columns])

    sim_df = compute_causal_same_product_max_cosine(
        hist_nolabel,
        test_nolabel,
        vectorizer=vec,
        freq=sp["snapshot_freq"],
        high_sim_threshold=float(ea_cfg["high_sim_cosine"]),
    )
    lsh_cfg = LshConfig.from_dict({**cfg["frozen_lsh"], "random_state": seed})
    lsh_sig_df, test_lsh_pairs_df, lsh_summ = compute_causal_test_lsh_signals(
        hist_nolabel,
        test_nolabel,
        lsh_config=lsh_cfg,
        vectorizer=vec,
        freq=sp["snapshot_freq"],
    )
    test_lsh_pairs_df.to_csv(out_dir / "test_lsh_near_dup_pairs.csv", index=False)

    # ------------------------------------------------------------------ Single-shot Test Evaluation
    _log("6/6 Running single-shot frozen Test evaluation & content Error Analysis")
    y_tr = train_dual["label"].to_numpy()
    y_va = val_dual["label"].to_numpy()
    y_te = test_dual["label"].to_numpy()

    # Model 1: Frozen Text-Only (pure linguistic failure analysis)
    p_te_txt, val_m_txt, test_m_txt = _train_val_test_lr(
        X_tr_txt, y_tr, X_va_txt, y_va, X_te_txt, y_te,
        C=float(spec["C"]), seed=seed, k_values=k_values,
    )

    # Model 2: Frozen B1 + Text (TV5 causal non-text features + TV3 frozen text representation)
    ext = B1FeatureExtractor(
        tfidf_max_features=10,
        tfidf_ngram_range=(1, 1),
        tfidf_min_df=5,
        snapshot_freq=sp["snapshot_freq"],
        recent_window_days=int(cfg.get("b1_recent_window_days", 7)),
    )
    X_tr_b1 = ext.fit_transform(train_df)
    X_va_b1 = ext.transform(val_df, history_df=train_df)
    train_val_hist = pd.concat([train_df, val_df], ignore_index=True)
    X_te_b1 = ext.transform(test_df, history_df=train_val_hist)

    non_text_cols = (
        list(B0_FEATURE_NAMES)
        + list(BEHAVIORAL_USER_FEATURES)
        + list(PRODUCT_FEATURES)
        + list(TIME_INTERACTION_FEATURES)
    )
    tab_scaler = StandardScaler()
    X_tr_tab = sparse.csr_matrix(
        tab_scaler.fit_transform(np.nan_to_num(X_tr_b1[non_text_cols].to_numpy(dtype=np.float32), nan=0.0))
    )
    X_va_tab = sparse.csr_matrix(
        tab_scaler.transform(np.nan_to_num(X_va_b1[non_text_cols].to_numpy(dtype=np.float32), nan=0.0))
    )
    X_te_tab = sparse.csr_matrix(
        tab_scaler.transform(np.nan_to_num(X_te_b1[non_text_cols].to_numpy(dtype=np.float32), nan=0.0))
    )

    p_te_b1, val_m_b1, test_m_b1 = _train_val_test_lr(
        sparse.hstack([X_tr_tab, X_tr_txt], format="csr"),
        y_tr,
        sparse.hstack([X_va_tab, X_va_txt], format="csr"),
        y_va,
        sparse.hstack([X_te_tab, X_te_txt], format="csr"),
        y_te,
        C=float(spec["C"]),
        seed=seed,
        k_values=k_values,
    )

    # Extra causal user-history columns for diagnosing cold-start FPs
    extra_user_df = pd.DataFrame(
        {
            "review_id": test_dual["review_id"].astype(str).values,
            "user_review_count": X_te_b1["user_review_count"].to_numpy(dtype=float),
            "user_is_singleton": X_te_b1["user_is_singleton"].to_numpy(dtype=float),
            "product_review_count": X_te_b1["product_review_count"].to_numpy(dtype=float),
        }
    )

    models_to_analyze: list[tuple[str, str, np.ndarray, dict, dict]] = [
        ("text_only", f"TextOnly_{spec['name']}", p_te_txt, val_m_txt, test_m_txt),
        ("b1_text", f"B1+{spec['name']}", p_te_b1, val_m_b1, test_m_b1),
    ]

    # Optional external predictions hook (e.g., TV1 official B3 LightGBM Test predictions)
    if external_predictions is not None:
        ext_df = (
            pd.read_parquet(external_predictions)
            if external_predictions.suffix.lower() == ".parquet"
            else pd.read_csv(external_predictions, dtype={"review_id": str})
        )
        merged_ext = test_dual[["review_id"]].astype(str).merge(
            ext_df[["review_id", "y_prob"]], on="review_id", how="left", validate="one_to_one"
        )
        if merged_ext["y_prob"].isna().any():
            raise ValueError("External predictions missing some Test review_ids")
        p_ext = merged_ext["y_prob"].to_numpy(dtype=float)
        thresh_ext = float(external_threshold) if external_threshold is not None else 0.5
        test_m_ext = compute_all_metrics(
            y_te, p_ext, k_values=k_values, threshold=thresh_ext, tune_threshold=False
        )
        models_to_analyze.append(
            ("external", external_model_name, p_ext, {"best_threshold": thresh_ext}, test_m_ext)
        )

    metrics_rows: list[dict] = []
    slice_dfs: list[pd.DataFrame] = []
    summary_models: dict[str, dict] = {}

    for slug, model_label, p_te, val_m, test_m in models_to_analyze:
        thresh = float(test_m["threshold_used"])
        metrics_rows.append(
            {
                "model": model_label,
                "split": "val_frozen_ref",
                "threshold_used": round(thresh, 4),
                "auc_roc": round(float(val_m.get("auc_roc", float("nan"))), 4),
                "average_precision": round(float(val_m.get("average_precision", float("nan"))), 4),
                "f1_at_threshold": round(float(val_m.get("f1_at_best_threshold", float("nan"))), 4),
                "precision_at_threshold": round(float(val_m.get("precision_at_best_threshold", float("nan"))), 4),
                "recall_at_threshold": round(float(val_m.get("recall_at_best_threshold", float("nan"))), 4),
                "precision@100": round(float(val_m.get("precision@100", float("nan"))), 4),
                "precision@500": round(float(val_m.get("precision@500", float("nan"))), 4),
                "precision@1000": round(float(val_m.get("precision@1000", float("nan"))), 4),
            }
        )
        metrics_rows.append(
            {
                "model": model_label,
                "split": "test_final_single_shot",
                "threshold_used": round(thresh, 4),
                "auc_roc": round(float(test_m["auc_roc"]), 4),
                "average_precision": round(float(test_m["average_precision"]), 4),
                "f1_at_threshold": round(float(test_m["f1_binary"]), 4),
                "precision_at_threshold": round(float(test_m["precision_binary"]), 4),
                "recall_at_threshold": round(float(test_m["recall_binary"]), 4),
                "precision@100": round(float(test_m["precision@100"]), 4),
                "precision@500": round(float(test_m["precision@500"]), 4),
                "precision@1000": round(float(test_m["precision@1000"]), 4),
            }
        )

        eval_df = build_error_analysis_frame(
            test_dual,
            y_prob=p_te,
            threshold=thresh,
            sim_df=sim_df,
            lsh_sig_df=lsh_sig_df,
            extra_cols_df=extra_user_df,
        )
        outcome_df, tax_df = summarize_error_taxonomy(
            eval_df,
            short_word_cutoff=int(ea_cfg["short_word_cutoff"]),
            very_short_word_cutoff=int(ea_cfg["very_short_word_cutoff"]),
            high_sim_cosine=float(ea_cfg["high_sim_cosine"]),
        )
        slices_df = compute_slice_metrics_by_text_properties(eval_df, model_name=model_label)
        cases_df = extract_error_case_studies(
            eval_df,
            n_per_category=int(ea_cfg["cases_per_category"]),
            short_word_cutoff=int(ea_cfg["very_short_word_cutoff"]),
            high_sim_cosine=float(ea_cfg["high_sim_cosine"]),
        )

        outcome_df.to_csv(out_dir / f"outcome_profile_{slug}.csv", index=False)
        tax_df.to_csv(out_dir / f"error_taxonomy_{slug}.csv", index=False)
        cases_df.to_csv(out_dir / f"error_cases_{slug}.csv", index=False)
        slice_dfs.append(slices_df)

        summary_models[slug] = {
            "model_label": model_label,
            "frozen_threshold_from_val": round(thresh, 6),
            "test_metrics": {k: round(float(v), 4) for k, v in test_m.items()},
            "confusion_counts": {
                row["outcome"]: int(row["count"]) for row in outcome_df.to_dict(orient="records")
            },
            "taxonomy": tax_df[
                ["error_type", "category", "count", "share_within_error_type", "median_words"]
            ].to_dict(orient="records"),
        }

    pd.DataFrame(metrics_rows).to_csv(out_dir / "test_metrics_frozen.csv", index=False)
    pd.concat(slice_dfs, ignore_index=True).to_csv(out_dir / "error_slices_by_text.csv", index=False)

    summary = {
        "stage": cfg["stage"],
        "owner": cfg["owner"],
        "dataset": cfg["dataset"],
        "git_head": _git_head(),
        "random_state": seed,
        "split": {
            "train_size": int(len(train_dual)),
            "val_size": int(len(val_dual)),
            "test_size": int(len(test_dual)),
            "test_filtered_count": int(y_te.sum()),
            "test_filtered_rate": round(float(y_te.mean()), 4),
            "train_end": str(split_info["train_end"].date()),
            "val_start": str(split_info["val_start"].date()),
            "val_end": str(split_info["val_end"].date()),
            "test_start": str(split_info["test_start"].date()),
            "test_end": str(split_info["test_end"].date()),
        },
        "frozen_text_spec": spec,
        "frozen_lsh": cfg["frozen_lsh"],
        "test_lsh_causal_summary": {
            "corpus_total_reviews": int(lsh_summ["n_docs"]),
            "corpus_lsh_candidates": int(lsh_summ["n_candidates"]),
            "corpus_lsh_rescored_pairs": int(lsh_summ["n_rescored_pairs"]),
            "lsh_runtime_sec": lsh_summ["timing_sec"],
            "causal_pairs_involving_test": int(len(test_lsh_pairs_df)),
            "test_reviews_with_any_lsh_dup": int((lsh_sig_df["lsh_has_near_dup_any"] > 0).sum()),
            "test_reviews_with_diff_user_lsh_dup": int((lsh_sig_df["lsh_has_near_dup_diff_user"] > 0).sum()),
            "test_reviews_high_cos_ge035": int(
                (sim_df["max_cos_same_prod_diff_user"] >= float(ea_cfg["high_sim_cosine"])).sum()
            ),
        },
        "models": summary_models,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "stage4_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    _log(f"Done in {summary['total_runtime_sec']}s -> {out_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TV3 Stage 4 Frozen Test Evaluation & Content Error Analysis")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "text_stage4.json",
        help="Path to Stage 4 frozen config JSON",
    )
    parser.add_argument(
        "--external-predictions",
        type=Path,
        default=None,
        help="Optional CSV/Parquet with columns (review_id, y_prob) from TV1 official Test run",
    )
    parser.add_argument(
        "--external-threshold",
        type=float,
        default=None,
        help="Validation-frozen threshold for --external-predictions",
    )
    parser.add_argument(
        "--external-model-name",
        type=str,
        default="TV1_B3_Official",
        help="Model label for --external-predictions",
    )
    args = parser.parse_args()
    summary = run_stage4(
        args.config,
        external_predictions=args.external_predictions,
        external_threshold=args.external_threshold,
        external_model_name=args.external_model_name,
    )
    print("\n=== STAGE 4 FROZEN TEST SUMMARY ===")
    for slug, info in summary["models"].items():
        m = info["test_metrics"]
        print(
            f"  [{slug}] {info['model_label']} | thr(Val)={info['frozen_threshold_from_val']:.4f} | "
            f"AP={m['average_precision']:.4f} | AUC={m['auc_roc']:.4f} | "
            f"F1={m['f1_binary']:.4f} | P@100={m['precision@100']:.4f} | P@500={m['precision@500']:.4f} | "
            f"counts={info['confusion_counts']}"
        )


if __name__ == "__main__":
    main()
