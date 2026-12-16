"""Run TV3 (lanh) Stage 3 experiments on YelpZip:
  1) LSH Audit vs Exact All-Pairs (Train-only sample, Recall, Candidate FP, S-curve, Scaling)
  2) Validation-only N-gram & Text Representation Tuning (Text-only + B1 Integration)

Strict anti-leakage guarantee:
  - Uses TV5's `temporal_train_val_test_split` + `verify_no_leakage`.
  - Test split is IMMEDIATELY discarded and NEVER touched.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sklearn.feature_extraction.text import TfidfVectorizer
from src.temporal_split import temporal_train_val_test_split, verify_no_leakage
from text_pipeline.lsh_audit import (
    audit_lsh_configs,
    benchmark_lsh_vs_exact_scaling,
    select_audit_sample,
)
from text_pipeline.lsh_similarity import LshConfig, find_near_duplicate_pairs_lsh
from text_pipeline.preprocess import PreprocessConfig
from text_pipeline.text_tuning import (
    TextRepresentationSpec,
    default_stage3_text_specs,
    evaluate_b1_integration_grid,
    evaluate_text_representation_grid,
    prepare_dual_corpus_for_tuning,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_stage3(config_path: Path) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("random_state", 42))

    t_all = time.perf_counter()
    _log(f"1/5 Loading dataset: {cfg['input_path']}")
    df = pd.read_parquet(PROJECT_ROOT / cfg["input_path"])
    df["label"] = df["label"].astype(int)
    df["rating"] = df["rating"].astype(float)
    df["text"] = df["text"].astype(object).where(df["text"].notna(), "")

    sp = cfg["split"]
    _log("2/5 Splitting Train/Val/Test using TV5 temporal protocol (discarding Test immediately)")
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

    n_test_untouched = len(test_df)
    # Explicitly drop test_df reference so Stage 3 cannot touch Test.
    del test_df

    _log(f"  Train={len(train_df):,} | Val={len(val_df):,} | Test={n_test_untouched:,} (LOCKED/UNTOUCHED)")

    prep_cfg = PreprocessConfig()
    _log("3/5 Preprocessing dual-text corpus (Train & Val only)")
    train_dual = prepare_dual_corpus_for_tuning(train_df, preprocess_config=prep_cfg)
    val_dual = prepare_dual_corpus_for_tuning(val_df, preprocess_config=prep_cfg)

    # ------------------------------------------------------------------ Part A: LSH Audit
    lsh_cfg = cfg["lsh_audit"]
    thresholds = [float(t) for t in lsh_cfg["thresholds"]]
    audit_configs = [
        LshConfig.from_dict(
            {
                **c,
                "max_bucket_size": lsh_cfg["max_bucket_size"],
                "random_state": seed,
            }
        )
        for c in lsh_cfg["configs"]
    ]

    _log(
        f"4/5 Running LSH Audit vs Exact All-Pairs on Train sample "
        f"(N={lsh_cfg['sample_size']}, strategy={lsh_cfg['strategy']})"
    )
    sample_primary = select_audit_sample(
        train_dual,
        sample_size=int(lsh_cfg["sample_size"]),
        strategy=str(lsh_cfg["strategy"]),
        random_state=seed,
    )
    audit_df, scurve_df, exact_meta = audit_lsh_configs(
        sample_primary, configs=audit_configs, thresholds=thresholds
    )
    audit_df.to_csv(out_dir / "lsh_audit_primary.csv", index=False)
    scurve_df.to_csv(out_dir / "lsh_scurve_primary.csv", index=False)

    # Secondary audit on chronological window (verify robustness across sampling schemes)
    _log(
        f"  Secondary LSH Audit on chronological Train window "
        f"(N={lsh_cfg['secondary_sample_size']}, strategy={lsh_cfg['secondary_strategy']})"
    )
    sample_secondary = select_audit_sample(
        train_dual,
        sample_size=int(lsh_cfg["secondary_sample_size"]),
        strategy=str(lsh_cfg["secondary_strategy"]),
        random_state=seed,
    )
    # Audit the 3 core word-3 configs on secondary sample
    core_configs = [c for c in audit_configs if c.shingle_type == "word" and c.shingle_size == 3 and c.num_perm == 128]
    audit_sec_df, _, exact_meta_sec = audit_lsh_configs(
        sample_secondary, configs=core_configs, thresholds=thresholds
    )
    audit_sec_df.to_csv(out_dir / "lsh_audit_chronological.csv", index=False)

    # Scaling curve (Exact vs LSH runtime & candidate reduction up to full Train)
    _log("  Running LSH vs Exact scaling benchmark across sample sizes")
    scaling_cfg = LshConfig.from_dict({**lsh_cfg["scaling_config"], "random_state": seed})
    scaling_df = benchmark_lsh_vs_exact_scaling(
        train_dual,
        config=scaling_cfg,
        sample_sizes=lsh_cfg["scaling_sample_sizes"],
        exact_max_n=int(lsh_cfg["scaling_exact_max_n"]),
    )
    scaling_df.to_csv(out_dir / "lsh_scaling.csv", index=False)

    # Export actual rescored near-duplicate pairs on full Train (exact Jaccard + Train-fit TF-IDF Cosine)
    _log("  Exporting full-Train near-duplicate pairs (exact Jaccard + Train-fit TF-IDF Cosine)")
    train_nolabel = train_dual.drop(columns=[c for c in ("label", "label_raw") if c in train_dual.columns])
    rescore_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.95,
        max_features=20000,
        sublinear_tf=True,
        norm="l2",
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
    )
    rescore_vec.fit(train_nolabel["text_clean"].fillna("").tolist())
    near_dup_df, near_dup_meta = find_near_duplicate_pairs_lsh(
        train_nolabel, config=scaling_cfg, tfidf_vectorizer=rescore_vec
    )
    ts_map = dict(zip(train_nolabel["review_id"], pd.to_datetime(train_nolabel["timestamp"]).dt.strftime("%Y-%m-%d")))
    txt_map = dict(
        zip(
            train_nolabel["review_id"],
            train_nolabel["text_raw"].str.replace(r"\s+", " ", regex=True).str.slice(0, 120),
        )
    )
    near_dup_df["timestamp_1"] = near_dup_df["review_id_1"].map(ts_map)
    near_dup_df["timestamp_2"] = near_dup_df["review_id_2"].map(ts_map)
    near_dup_df["text_preview_1"] = near_dup_df["review_id_1"].map(txt_map)
    near_dup_df["text_preview_2"] = near_dup_df["review_id_2"].map(txt_map)
    near_dup_df.drop(columns=["idx_1", "idx_2"]).to_csv(
        out_dir / "lsh_near_dup_pairs_train.csv", index=False
    )

    # ------------------------------------------------------------------ Part B: Validation N-gram & Text Tuning
    tune_cfg = cfg["text_tuning"]
    k_values = [int(k) for k in tune_cfg["k_values"]]
    specs = default_stage3_text_specs()
    _log(f"5/5 Tuning {len(specs)} text/n-gram representations on Validation (Train-only fit)")
    text_tuning_df = evaluate_text_representation_grid(
        train_dual, val_dual, specs=specs, k_values=k_values
    )
    text_tuning_df.to_csv(out_dir / "text_tuning_val.csv", index=False)

    # Also evaluate key candidates inside TV5's causal B1 tabular pipeline (Train -> Validation)
    b1_candidate_names = [
        "word_1_2_500_b1default",
        "word_1_1_20k",
        "word_1_2_20k",
        "word_1_2_20k_C0.25",
        "word_1_2_20k_plus_surface_C0.25",
        "hybrid_w12_c35_plus_surface_C0.25",
        "word_1_2_20k_svd64_plus_surface",
    ]
    spec_by_name = {s.name: s for s in specs}
    b1_specs: list[TextRepresentationSpec] = [
        spec_by_name[n] for n in b1_candidate_names if n in spec_by_name
    ]
    # Add best from text-only tuning if not already included
    top_text_name = str(text_tuning_df.iloc[0]["name"])
    if top_text_name not in {s.name for s in b1_specs} and top_text_name in spec_by_name:
        b1_specs.append(spec_by_name[top_text_name])

    _log(f"  Evaluating {len(b1_specs)} text representations inside causal B1 on Validation")
    b1_integration_df = evaluate_b1_integration_grid(
        train_dual,
        val_dual,
        specs=b1_specs,
        snapshot_freq=sp["snapshot_freq"],
        recent_window_days=int(tune_cfg.get("recent_window_days", 7)),
        k_values=k_values,
    )
    b1_integration_df.to_csv(out_dir / "b1_text_integration_val.csv", index=False)

    # Summary JSON
    audit_tau05 = audit_df[audit_df["threshold"] == 0.5].sort_values(
        ["recall", "speedup_vs_exact"], ascending=[False, False]
    )
    summary = {
        "stage": cfg["stage"],
        "dataset": cfg["dataset"],
        "split": {
            "train_size": int(len(train_dual)),
            "val_size": int(len(val_dual)),
            "test_size_untouched": int(n_test_untouched),
            "train_end": str(split_info["train_end"].date()),
            "val_start": str(split_info["val_start"].date()),
            "val_end": str(split_info["val_end"].date()),
        },
        "lsh_audit_exact_meta_primary": exact_meta,
        "lsh_audit_exact_meta_chronological": exact_meta_sec,
        "lsh_audit_tau05_summary": audit_tau05[
            [
                "config_id",
                "inflection_tau",
                "exact_true_pairs",
                "lsh_candidates",
                "tp_after_rescore",
                "missed_fn",
                "fp_after_rescore",
                "recall",
                "candidate_fp_rate_before_rescore",
                "precision_after_rescore",
                "candidate_reduction_ratio",
                "exact_total_sec",
                "lsh_total_sec",
                "speedup_vs_exact",
                "exact_peak_py_mb",
                "lsh_peak_py_mb",
            ]
        ].to_dict(orient="records"),
        "lsh_full_train_near_duplicates": {
            **near_dup_meta,
            "n_same_user_pairs": int(near_dup_df["same_user"].sum()),
            "n_diff_user_pairs": int((near_dup_df["same_user"] == 0).sum()),
            "n_same_product_pairs": int(near_dup_df["same_product"].sum()),
            "n_diff_user_same_product_pairs": int(
                ((near_dup_df["same_user"] == 0) & (near_dup_df["same_product"] == 1)).sum()
            ),
            "mean_exact_jaccard": round(float(near_dup_df["exact_jaccard"].mean()), 4)
            if len(near_dup_df)
            else 0.0,
            "mean_exact_tfidf_cosine": round(float(near_dup_df["exact_tfidf_cosine"].mean()), 4)
            if len(near_dup_df)
            else 0.0,
        },
        "best_text_only_val": text_tuning_df.iloc[0][
            ["name", "average_precision", "auc_roc", "f1_at_best_threshold", "precision@100", "precision@500", "feature_dim"]
        ].to_dict(),
        "best_b1_integration_val": b1_integration_df.iloc[0][
            ["name", "average_precision", "auc_roc", "f1_at_best_threshold", "precision@100", "precision@500", "total_feature_dim"]
        ].to_dict(),
        "total_runtime_sec": round(time.perf_counter() - t_all, 2),
    }
    (out_dir / "stage3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    _log(f"Done in {summary['total_runtime_sec']}s -> {out_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TV3 Stage 3 LSH Audit & Validation Text Tuning")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "text_stage3.json",
        help="Path to Stage 3 config JSON",
    )
    args = parser.parse_args()
    summary = run_stage3(args.config)
    print("\n=== BEST TEXT-ONLY (VALIDATION) ===")
    print(json.dumps(summary["best_text_only_val"], indent=2))
    print("\n=== BEST B1 + TEXT (VALIDATION) ===")
    print(json.dumps(summary["best_b1_integration_val"], indent=2))


if __name__ == "__main__":
    main()
