"""P2: Validation-only n-gram & text representation tuning (strictly Train -> Val)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .preprocess import (
    NEGATION_WORDS,
    PreprocessConfig,
    build_dual_text_corpus,
    strip_negation_from_stopwords,
)
from .tfidf_features import _sparse_row_stats

SURFACE_FEATURE_COLS = [
    "text_char_len",
    "text_clean_char_len",
    "text_word_count",
    "text_raw_word_count",
    "text_avg_word_len",
    "text_sentence_count",
    "text_uppercase_ratio",
    "text_digit_ratio",
    "text_exclamation_count",
    "text_question_count",
    "text_unique_word_ratio",
    "text_negation_count",
    "text_has_negation",
    "text_is_empty",
]


@dataclass(frozen=True)
class TextRepresentationSpec:
    """Hyperparameter specification for a candidate text representation evaluated on Validation."""

    name: str
    group: str = "ngram"  # Experiment family: ngram | preprocess | vocab | weighting | dense | reg
    text_source: str = "clean"  # "clean" | "clean_no_negation" | "raw"
    analyzer: str = "word"  # "word" | "char_wb" | "hybrid"
    ngram_range: tuple[int, int] = (1, 2)
    char_ngram_range: tuple[int, int] = (3, 5)
    min_df: int = 5
    max_df: float = 0.95
    max_features: int | None = 20000
    char_max_features: int | None = 20000
    sublinear_tf: bool = True
    use_stopwords: bool = False
    include_surface_features: bool = False
    svd_components: int = 0
    C: float = 1.0
    random_state: int = 42


def _assert_strict_train_val(train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    """Enforce Train/Val anti-leakage boundary before fitting or scoring."""
    if train_df.empty or val_df.empty:
        raise ValueError("train_df and val_df must both be non-empty")
    if "split" in train_df.columns:
        bad_tr = set(train_df["split"].unique()) - {"train"}
        if bad_tr:
            raise ValueError(f"Anti-leakage violation: train_df contains non-train splits {bad_tr}")
    if "split" in val_df.columns:
        bad_va = set(val_df["split"].unique()) - {"val"}
        if bad_va:
            raise ValueError(f"Anti-leakage violation: val_df contains non-val splits {bad_va}")
    ts_col = "timestamp_utc" if "timestamp_utc" in train_df.columns else "timestamp"
    if ts_col in train_df.columns and ts_col in val_df.columns:
        tr_max = pd.to_datetime(train_df[ts_col]).max()
        va_min = pd.to_datetime(val_df[ts_col]).min()
        if tr_max >= va_min:
            raise ValueError(
                f"Anti-leakage violation: train max timestamp ({tr_max}) >= val min ({va_min})"
            )


def _strip_negations_from_text(text: str) -> str:
    """Ablation helper: remove negation tokens to measure impact of negation preservation."""
    if not text:
        return ""
    return " ".join(tok for tok in text.split() if tok.lower() not in NEGATION_WORDS)


def prepare_dual_corpus_for_tuning(
    df: pd.DataFrame,
    preprocess_config: PreprocessConfig | None = None,
) -> pd.DataFrame:
    """Ensure `text_raw`, `text_clean`, and surface features exist on a DataFrame without touching labels."""
    work = df.copy()
    if "text_raw" not in work.columns:
        work["text_raw"] = work["text"].apply(lambda x: "" if pd.isna(x) else str(x))
    if "text_clean" not in work.columns or any(c not in work.columns for c in SURFACE_FEATURE_COLS):
        work = build_dual_text_corpus(work, config=preprocess_config)
    return work


def _select_texts(df: pd.DataFrame, text_source: str) -> list[str]:
    if text_source == "clean":
        return df["text_clean"].fillna("").astype(str).tolist()
    if text_source == "clean_no_negation":
        return [_strip_negations_from_text(t) for t in df["text_clean"].fillna("").astype(str).tolist()]
    if text_source == "raw":
        return df["text_raw"].fillna("").astype(str).tolist()
    raise ValueError(f"Unsupported text_source: {text_source!r}")


def _build_vectorizer(
    spec: TextRepresentationSpec,
    mode: str,
) -> TfidfVectorizer:
    if mode == "word":
        if spec.use_stopwords:
            sw = (
                strip_negation_from_stopwords(ENGLISH_STOP_WORDS)
                if spec.text_source == "clean"
                else sorted(ENGLISH_STOP_WORDS)
            )
        else:
            sw = None
        return TfidfVectorizer(
            analyzer="word",
            ngram_range=spec.ngram_range,
            min_df=spec.min_df,
            max_df=spec.max_df,
            max_features=spec.max_features,
            sublinear_tf=spec.sublinear_tf,
            norm="l2",
            stop_words=sw,
            lowercase=(spec.text_source == "raw"),
            token_pattern=r"(?u)\b\w+\b",
        )
    if mode == "char_wb":
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=spec.char_ngram_range,
            min_df=spec.min_df,
            max_df=spec.max_df,
            max_features=spec.char_max_features if spec.analyzer == "hybrid" else spec.max_features,
            sublinear_tf=spec.sublinear_tf,
            norm="l2",
            lowercase=(spec.text_source == "raw"),
        )
    raise ValueError(f"Unsupported vectorizer mode: {mode!r}")


def fit_transform_text_spec(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    spec: TextRepresentationSpec,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, dict[str, Any]]:
    """Fit text vectorizer (and optional SVD/surface scaler) strictly on Train, then transform Val."""
    _assert_strict_train_val(train_df, val_df)
    tr_texts = _select_texts(train_df, spec.text_source)
    va_texts = _select_texts(val_df, spec.text_source)

    t0 = time.perf_counter()
    if spec.analyzer == "word":
        vec = _build_vectorizer(spec, "word")
        X_tr = vec.fit_transform(tr_texts).tocsr()
        X_va = vec.transform(va_texts).tocsr()
        vocab_size = len(vec.vocabulary_)
    elif spec.analyzer == "char_wb":
        vec = _build_vectorizer(spec, "char_wb")
        X_tr = vec.fit_transform(tr_texts).tocsr()
        X_va = vec.transform(va_texts).tocsr()
        vocab_size = len(vec.vocabulary_)
    elif spec.analyzer == "hybrid":
        vec_w = _build_vectorizer(spec, "word")
        vec_c = _build_vectorizer(spec, "char_wb")
        X_tr_w = vec_w.fit_transform(tr_texts).tocsr()
        X_va_w = vec_w.transform(va_texts).tocsr()
        X_tr_c = vec_c.fit_transform(tr_texts).tocsr()
        X_va_c = vec_c.transform(va_texts).tocsr()
        X_tr = sparse.hstack([X_tr_w, X_tr_c], format="csr")
        X_va = sparse.hstack([X_va_w, X_va_c], format="csr")
        vocab_size = len(vec_w.vocabulary_) + len(vec_c.vocabulary_)
    else:
        raise ValueError(f"Unsupported analyzer: {spec.analyzer!r}")

    if spec.svd_components > 0:
        n_comp = min(spec.svd_components, min(X_tr.shape) - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=spec.random_state)
        X_tr_dense = svd.fit_transform(X_tr)
        X_va_dense = svd.transform(X_va)
        scaler_svd = StandardScaler()
        X_tr_repr = sparse.csr_matrix(scaler_svd.fit_transform(X_tr_dense))
        X_va_repr = sparse.csr_matrix(scaler_svd.transform(X_va_dense))
        effective_dim = n_comp
    else:
        X_tr_repr = X_tr
        X_va_repr = X_va
        effective_dim = X_tr.shape[1]

    if spec.include_surface_features:
        tr_stats = _sparse_row_stats(X_tr)
        va_stats = _sparse_row_stats(X_va)
        tr_surf = pd.concat(
            [train_df[SURFACE_FEATURE_COLS].reset_index(drop=True), tr_stats.reset_index(drop=True)],
            axis=1,
        ).to_numpy(dtype=np.float32)
        va_surf = pd.concat(
            [val_df[SURFACE_FEATURE_COLS].reset_index(drop=True), va_stats.reset_index(drop=True)],
            axis=1,
        ).to_numpy(dtype=np.float32)
        surf_scaler = StandardScaler()
        tr_surf_s = surf_scaler.fit_transform(np.nan_to_num(tr_surf, nan=0.0))
        va_surf_s = surf_scaler.transform(np.nan_to_num(va_surf, nan=0.0))
        X_tr_repr = sparse.hstack([X_tr_repr, sparse.csr_matrix(tr_surf_s)], format="csr")
        X_va_repr = sparse.hstack([X_va_repr, sparse.csr_matrix(va_surf_s)], format="csr")
        effective_dim = X_tr_repr.shape[1]

    vec_sec = time.perf_counter() - t0
    meta = {
        "vocab_size": int(vocab_size),
        "feature_dim": int(effective_dim),
        "vectorize_sec": round(vec_sec, 4),
    }
    return X_tr_repr, X_va_repr, meta


def evaluate_text_representation_grid(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    specs: Sequence[TextRepresentationSpec],
    k_values: Sequence[int] = (100, 500, 1000),
    compute_metrics_fn: Any = None,
) -> pd.DataFrame:
    """
    Evaluate all candidate TextRepresentationSpec configurations strictly on Train -> Validation.
    Uses `compute_all_metrics` (with `tune_threshold=True` on Validation).
    """
    _assert_strict_train_val(train_df, val_df)
    if compute_metrics_fn is None:
        from src.eval.metrics import compute_all_metrics

        compute_metrics_fn = compute_all_metrics

    y_tr = train_df["label"].astype(int).to_numpy()
    y_va = val_df["label"].astype(int).to_numpy()
    rows: list[dict[str, Any]] = []

    for spec in specs:
        X_tr, X_va, meta = fit_transform_text_spec(train_df, val_df, spec)
        t_fit0 = time.perf_counter()
        clf = LogisticRegression(
            C=spec.C,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=spec.random_state,
        )
        clf.fit(X_tr, y_tr)
        y_prob = clf.predict_proba(X_va)[:, 1]
        fit_sec = time.perf_counter() - t_fit0

        metrics = compute_metrics_fn(
            y_va,
            y_prob,
            k_values=list(k_values),
            tune_threshold=True,
        )
        rows.append(
            {
                "name": spec.name,
                "group": spec.group,
                "text_source": spec.text_source,
                "analyzer": spec.analyzer,
                "ngram_range": str(spec.ngram_range),
                "char_ngram_range": str(spec.char_ngram_range) if spec.analyzer != "word" else "-",
                "min_df": spec.min_df,
                "max_features": spec.max_features,
                "sublinear_tf": spec.sublinear_tf,
                "use_stopwords": spec.use_stopwords,
                "include_surface": spec.include_surface_features,
                "svd_components": spec.svd_components,
                "C": spec.C,
                "vocab_size": meta["vocab_size"],
                "feature_dim": meta["feature_dim"],
                "vectorize_sec": meta["vectorize_sec"],
                "train_sec": round(fit_sec, 4),
                **metrics,
            }
        )

    out = pd.DataFrame(rows)
    if "average_precision" in out.columns:
        out = out.sort_values("average_precision", ascending=False).reset_index(drop=True)
    return out


def evaluate_text_with_behavior_grid(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    specs: Sequence[TextRepresentationSpec],
    snapshot_freq: str = "W",
    recent_window_days: int = 7,
    k_values: Sequence[int] = (100, 500, 1000),
    compute_metrics_fn: Any = None,
) -> pd.DataFrame:
    """
    Evaluate candidate text representations on top of P1's causal behavior features
    (Raw + User causal + Product causal + Time interaction + Candidate Text Representation)
    using LogisticRegression strictly on Train -> Validation.
    """
    _assert_strict_train_val(train_df, val_df)
    if compute_metrics_fn is None:
        from src.eval.metrics import compute_all_metrics

        compute_metrics_fn = compute_all_metrics

    from src.behavior.behavior_features import (
        RAW_FEATURE_NAMES,
        BEHAVIORAL_USER_FEATURES,
        PRODUCT_FEATURES,
        TIME_INTERACTION_FEATURES,
        BehaviorFeatureExtractor,
    )

    # Extract causal non-text P1 features ONCE (fit on Train, transform Val with Train history)
    ext = BehaviorFeatureExtractor(
        tfidf_max_features=10,  # dummy minimal TF-IDF; we discard its tfidf_* cols below
        tfidf_ngram_range=(1, 1),
        tfidf_min_df=5,
        snapshot_freq=snapshot_freq,
        recent_window_days=recent_window_days,
    )
    X_tr_behavior = ext.fit_transform(train_df)
    X_va_behavior = ext.transform(val_df, history_df=train_df)

    non_text_cols = (
        list(RAW_FEATURE_NAMES)
        + list(BEHAVIORAL_USER_FEATURES)
        + list(PRODUCT_FEATURES)
        + list(TIME_INTERACTION_FEATURES)
    )
    tab_scaler = StandardScaler()
    X_tr_tab = sparse.csr_matrix(
        tab_scaler.fit_transform(
            np.nan_to_num(X_tr_behavior[non_text_cols].to_numpy(dtype=np.float32), nan=0.0)
        )
    )
    X_va_tab = sparse.csr_matrix(
        tab_scaler.transform(
            np.nan_to_num(X_va_behavior[non_text_cols].to_numpy(dtype=np.float32), nan=0.0)
        )
    )

    y_tr = train_df["label"].astype(int).to_numpy()
    y_va = val_df["label"].astype(int).to_numpy()
    rows: list[dict[str, Any]] = []

    # Reference: P1 non-text features only (to measure exact text lift)
    clf_nt = LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced", solver="lbfgs", random_state=42
    )
    clf_nt.fit(X_tr_tab, y_tr)
    met_nt = compute_metrics_fn(
        y_va, clf_nt.predict_proba(X_va_tab)[:, 1], k_values=list(k_values), tune_threshold=True
    )
    rows.append(
        {
            "name": "behavior_only",
            "analyzer": "none",
            "ngram_range": "-",
            "max_features": 0,
            "C": 1.0,
            "total_feature_dim": int(X_tr_tab.shape[1]),
            "vectorize_sec": 0.0,
            "train_sec": 0.0,
            **met_nt,
        }
    )

    for spec in specs:
        X_tr_txt, X_va_txt, meta = fit_transform_text_spec(train_df, val_df, spec)
        X_tr_full = sparse.hstack([X_tr_tab, X_tr_txt], format="csr")
        X_va_full = sparse.hstack([X_va_tab, X_va_txt], format="csr")

        t0 = time.perf_counter()
        clf = LogisticRegression(
            C=spec.C,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=spec.random_state,
        )
        clf.fit(X_tr_full, y_tr)
        y_prob = clf.predict_proba(X_va_full)[:, 1]
        fit_sec = time.perf_counter() - t0

        met = compute_metrics_fn(
            y_va, y_prob, k_values=list(k_values), tune_threshold=True
        )
        rows.append(
            {
                "name": f"behavior+{spec.name}",
                "analyzer": spec.analyzer,
                "ngram_range": str(spec.ngram_range),
                "max_features": spec.max_features,
                "C": spec.C,
                "total_feature_dim": int(X_tr_full.shape[1]),
                "vectorize_sec": meta["vectorize_sec"],
                "train_sec": round(fit_sec, 4),
                **met,
            }
        )

    out = pd.DataFrame(rows)
    if "average_precision" in out.columns:
        out = out.sort_values("average_precision", ascending=False).reset_index(drop=True)
    return out


def default_text_specs() -> list[TextRepresentationSpec]:
    """Curated, hypothesis-driven tuning grid for Validation."""
    return [
        # 1. N-gram order comparison (fixed vocab=20k, clean text, sublinear_tf=True, C=1.0)
        TextRepresentationSpec("word_1_1_20k", group="ngram", ngram_range=(1, 1), max_features=20000),
        TextRepresentationSpec("word_1_2_20k", group="ngram", ngram_range=(1, 2), max_features=20000),
        TextRepresentationSpec("word_1_3_20k", group="ngram", ngram_range=(1, 3), max_features=20000),
        TextRepresentationSpec("word_2_2_20k", group="ngram", ngram_range=(2, 2), max_features=20000),
        # 2. Character n-grams & Hybrid word + char
        TextRepresentationSpec(
            "char_wb_3_5_20k",
            group="char_hybrid",
            analyzer="char_wb",
            char_ngram_range=(3, 5),
            max_features=20000,
        ),
        TextRepresentationSpec(
            "hybrid_w12_c35_20k20k",
            group="char_hybrid",
            analyzer="hybrid",
            ngram_range=(1, 2),
            char_ngram_range=(3, 5),
            max_features=20000,
            char_max_features=20000,
        ),
        # 3. Preprocessing & Negation / Stopword ablation
        TextRepresentationSpec(
            "word_1_2_20k_stopwords_keep_neg",
            group="preprocess",
            ngram_range=(1, 2),
            max_features=20000,
            use_stopwords=True,
        ),
        TextRepresentationSpec(
            "word_1_2_20k_drop_negation",
            group="preprocess",
            text_source="clean_no_negation",
            ngram_range=(1, 2),
            max_features=20000,
        ),
        TextRepresentationSpec(
            "word_1_2_20k_raw_text",
            group="preprocess",
            text_source="raw",
            ngram_range=(1, 2),
            max_features=20000,
        ),
        # 4. Vocabulary size & TF weighting
        TextRepresentationSpec("word_1_2_500", group="vocab", ngram_range=(1, 2), max_features=500),
        TextRepresentationSpec("word_1_2_5k", group="vocab", ngram_range=(1, 2), max_features=5000),
        TextRepresentationSpec("word_1_2_50k", group="vocab", ngram_range=(1, 2), max_features=50000),
        TextRepresentationSpec(
            "word_1_2_20k_linear_tf",
            group="weighting",
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=False,
        ),
        TextRepresentationSpec(
            "word_1_2_20k_mindf2",
            group="weighting",
            ngram_range=(1, 2),
            min_df=2,
            max_features=20000,
        ),
        TextRepresentationSpec(
            "word_1_2_20k_mindf10",
            group="weighting",
            ngram_range=(1, 2),
            min_df=10,
            max_features=20000,
        ),
        # 5. Surface features + Dense SVD (for tabular/tree models)
        TextRepresentationSpec(
            "word_1_2_20k_plus_surface",
            group="surface_dense",
            ngram_range=(1, 2),
            max_features=20000,
            include_surface_features=True,
        ),
        TextRepresentationSpec(
            "word_1_2_20k_svd32_plus_surface",
            group="surface_dense",
            ngram_range=(1, 2),
            max_features=20000,
            svd_components=32,
            include_surface_features=True,
        ),
        TextRepresentationSpec(
            "word_1_2_20k_svd64_plus_surface",
            group="surface_dense",
            ngram_range=(1, 2),
            max_features=20000,
            svd_components=64,
            include_surface_features=True,
        ),
        # 6. Regularization sweep on top sparse representations (high-dim TF-IDF often prefers smaller C)
        TextRepresentationSpec(
            "word_1_2_20k_C0.25",
            group="regularization",
            ngram_range=(1, 2),
            max_features=20000,
            C=0.25,
        ),
        TextRepresentationSpec(
            "word_1_2_20k_C0.5",
            group="regularization",
            ngram_range=(1, 2),
            max_features=20000,
            C=0.5,
        ),
        TextRepresentationSpec(
            "word_1_2_20k_plus_surface_C0.25",
            group="regularization",
            ngram_range=(1, 2),
            max_features=20000,
            include_surface_features=True,
            C=0.25,
        ),
        TextRepresentationSpec(
            "hybrid_w12_c35_plus_surface_C0.25",
            group="regularization",
            analyzer="hybrid",
            ngram_range=(1, 2),
            char_ngram_range=(3, 5),
            max_features=20000,
            char_max_features=20000,
            include_surface_features=True,
            C=0.25,
        ),
    ]
