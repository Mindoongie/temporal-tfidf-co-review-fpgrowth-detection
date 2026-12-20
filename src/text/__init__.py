"""P2: văn bản (tiền xử lý, EDA, TF-IDF, MinHash/LSH, kiểm LSH, chọn biểu diễn văn bản)."""

from .preprocess import (
    NEGATION_WORDS,
    PreprocessConfig,
    assign_temporal_splits,
    build_dual_text_corpus,
    clean_text,
    extract_surface_features,
    load_reviews,
    parse_utc_timestamp,
    save_dataframe,
)
from .eda import run_text_eda, save_eda_outputs
from .tfidf_features import TfidfExtractor, TfidfConfig
from .lsh_similarity import (
    LshConfig,
    OFFICIAL_GCS_COLUMNS,
    build_shingle_sets,
    compute_minhash_signatures,
    compute_official_gcs_features,
    exact_jaccard,
    extract_shingles,
    find_near_duplicate_pairs_lsh,
    lsh_candidate_pairs,
    rescore_candidate_pairs,
)
from .near_duplicates import near_duplicate_features, near_duplicate_pairs
from .text_features import TextFeatureExtractor, style_features
from .lsh_audit import (
    audit_lsh_configs,
    benchmark_lsh_vs_exact_scaling,
    compute_exact_all_pairs_jaccard,
    select_audit_sample,
)
from .text_tuning import (
    TextRepresentationSpec,
    default_text_specs,
    evaluate_text_representation_grid,
    fit_transform_text_spec,
    prepare_dual_corpus_for_tuning,
)

__all__ = [
    "LshConfig",
    "NEGATION_WORDS",
    "OFFICIAL_GCS_COLUMNS",
    "PreprocessConfig",
    "TextFeatureExtractor",
    "TextRepresentationSpec",
    "TfidfExtractor",
    "TfidfConfig",
    "assign_temporal_splits",
    "audit_lsh_configs",
    "benchmark_lsh_vs_exact_scaling",
    "build_dual_text_corpus",
    "build_shingle_sets",
    "clean_text",
    "compute_exact_all_pairs_jaccard",
    "compute_minhash_signatures",
    "compute_official_gcs_features",
    "default_text_specs",
    "evaluate_text_representation_grid",
    "exact_jaccard",
    "extract_shingles",
    "extract_surface_features",
    "find_near_duplicate_pairs_lsh",
    "fit_transform_text_spec",
    "load_reviews",
    "lsh_candidate_pairs",
    "near_duplicate_features",
    "near_duplicate_pairs",
    "parse_utc_timestamp",
    "prepare_dual_corpus_for_tuning",
    "rescore_candidate_pairs",
    "run_text_eda",
    "save_dataframe",
    "save_eda_outputs",
    "select_audit_sample",
    "style_features",
]
