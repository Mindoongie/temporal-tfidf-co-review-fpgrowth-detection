"""Stage 3 (TV3): LSH Audit vs Exact All-Pairs (Recall, Candidate FP, S-curve, Speedup & RAM)."""

from __future__ import annotations

import time
import tracemalloc
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from .lsh_similarity import (
    LshConfig,
    build_shingle_sets,
    compute_minhash_signatures,
    exact_jaccard,
    lsh_candidate_pairs,
)
from .preprocess import PreprocessConfig, clean_text


def select_audit_sample(
    train_df: pd.DataFrame,
    sample_size: int = 3000,
    strategy: str = "product_cluster",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Build a deterministic, label-free Train-only audit sample for Exact All-Pairs vs LSH.

    Strategies:
      - 'product_cluster': takes complete Train reviews of top products up to `sample_size`
        so intra-product near-duplicate pairs remain intact.
      - 'chronological_window': takes the most recent contiguous `sample_size` Train reviews
        so coordinated temporal bursts remain intact.
      - 'random': uniform random sample (useful as a negative-control reference).
    """
    if "split" in train_df.columns:
        non_train = train_df[train_df["split"] != "train"]
        if not non_train.empty:
            raise ValueError(
                f"Anti-leakage violation: audit sample must use Train rows only, got {sorted(non_train['split'].unique())}"
            )

    work = train_df.drop(columns=[c for c in ("label", "label_raw") if c in train_df.columns]).copy()
    if len(work) <= sample_size:
        return work.reset_index(drop=True)

    if strategy == "product_cluster":
        prod_counts = work["product_id"].value_counts()
        picked: list[pd.DataFrame] = []
        total = 0
        for pid in prod_counts.index:
            sub = work[work["product_id"] == pid]
            if total + len(sub) <= sample_size or total == 0:
                picked.append(sub.iloc[: max(0, sample_size - total)])
                total += len(picked[-1])
            else:
                picked.append(sub.iloc[: sample_size - total])
                total = sample_size
            if total >= sample_size:
                break
        return pd.concat(picked, ignore_index=True)

    if strategy == "chronological_window":
        ts_col = "timestamp_utc" if "timestamp_utc" in work.columns else "timestamp"
        ordered = work.sort_values([ts_col, "review_id"], kind="mergesort")
        return ordered.tail(sample_size).reset_index(drop=True)

    if strategy == "random":
        return work.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    raise ValueError(f"Unsupported sample strategy: {strategy!r}")


def _shingle_sets_to_binary_csr(shingle_sets: Sequence[frozenset[str]]) -> sparse.csr_matrix:
    """Encode pre-filtered shingle sets into an exact binary document-shingle CSR matrix."""
    vocab: dict[str, int] = {}
    indptr = [0]
    indices: list[int] = []
    for s_set in shingle_sets:
        for sh in s_set:
            col = vocab.get(sh)
            if col is None:
                col = len(vocab)
                vocab[sh] = col
            indices.append(col)
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.float32)
    return sparse.csr_matrix(
        (data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(shingle_sets), len(vocab)),
        dtype=np.float32,
    )


def compute_exact_all_pairs_jaccard(
    shingle_sets: Sequence[frozenset[str]],
    min_threshold: float = 0.2,
    chunk_size: int = 1000,
) -> tuple[dict[tuple[int, int], float], dict[str, Any]]:
    """
    Compute exact Jaccard similarity for all pairs (i < j) with Jaccard >= min_threshold
    using chunked sparse matrix intersection (exact bit-for-bit match to |A ∩ B| / |A ∪ B|).
    """
    n_docs = len(shingle_sets)
    total_pairs = n_docs * (n_docs - 1) // 2

    tracemalloc.start()
    t0 = time.perf_counter()

    X = _shingle_sets_to_binary_csr(shingle_sets)
    sizes = np.asarray(X.sum(axis=1), dtype=np.float32).ravel()
    exact_pairs: dict[tuple[int, int], float] = {}

    for start in range(0, n_docs, chunk_size):
        end = min(start + chunk_size, n_docs)
        # Only compute upper triangle blocks: rows [start:end], cols [start:n_docs]
        inter_block = (X[start:end] @ X[start:].T).toarray().astype(np.float64, copy=False)
        row_sizes = sizes[start:end, None].astype(np.float64, copy=False)
        col_sizes = sizes[None, start:].astype(np.float64, copy=False)
        union_block = row_sizes + col_sizes - inter_block
        with np.errstate(divide="ignore", invalid="ignore"):
            jacc_block = np.where(union_block > 0, inter_block / union_block, 0.0)

        # Mask lower triangle & diagonal inside the [start:end, start:end] square
        block_h = end - start
        tril_r, tril_c = np.tril_indices(block_h)
        jacc_block[tril_r, tril_c] = 0.0

        hit_r, hit_c = np.nonzero(jacc_block >= min_threshold)
        for r_local, c_local in zip(hit_r.tolist(), hit_c.tolist()):
            i = start + r_local
            j = start + c_local
            exact_pairs[(i, j)] = float(jacc_block[r_local, c_local])

    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    stats = {
        "n_docs": int(n_docs),
        "total_possible_pairs": int(total_pairs),
        "min_threshold": float(min_threshold),
        "n_exact_pairs_ge_min": int(len(exact_pairs)),
        "exact_time_sec": round(elapsed, 4),
        "exact_peak_py_mb": round(peak_bytes / (1024 * 1024), 2),
    }
    return exact_pairs, stats


def audit_lsh_configs(
    sample_df: pd.DataFrame,
    configs: Sequence[LshConfig],
    thresholds: Sequence[float] = (0.3, 0.4, 0.5, 0.6, 0.7),
    preprocess_config: PreprocessConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Audit a list of LshConfig settings against Exact All-Pairs ground truth on `sample_df`.

    Returns:
      - audit_df: one row per (config, threshold) with Recall, Miss Rate, Candidate FP, Speedup, RAM
      - scurve_df: empirical vs theoretical capture rate per Jaccard similarity bin
      - exact_cache_meta: exact runtime/memory per unique shingle representation
    """
    if "text_clean" in sample_df.columns:
        texts_clean = sample_df["text_clean"].fillna("").astype(str).tolist()
    elif "text" in sample_df.columns:
        texts_clean = [
            clean_text(t, preprocess_config) if isinstance(t, str) else ""
            for t in sample_df["text"].tolist()
        ]
    else:
        raise ValueError("sample_df must contain 'text_clean' or 'text'")

    n_docs = len(texts_clean)
    total_pairs = n_docs * (n_docs - 1) // 2
    min_tau = min(0.1, float(min(thresholds)))

    # Cache shingle sets and exact all-pairs per (shingle_type, shingle_size, min_shingles)
    shingle_cache: dict[tuple[str, int, int], tuple[list[frozenset[str]], list[np.ndarray], float]] = {}
    exact_cache: dict[tuple[str, int, int], tuple[dict[tuple[int, int], float], dict[str, Any]]] = {}

    audit_rows: list[dict[str, Any]] = []
    scurve_rows: list[dict[str, Any]] = []
    bin_edges = [(0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]

    for cfg in configs:
        skey = (cfg.shingle_type, cfg.shingle_size, cfg.min_shingles)
        if skey not in shingle_cache:
            t_sh0 = time.perf_counter()
            s_sets, h_arrs = build_shingle_sets(
                texts_clean,
                shingle_type=cfg.shingle_type,
                shingle_size=cfg.shingle_size,
                min_shingles=cfg.min_shingles,
            )
            t_sh = time.perf_counter() - t_sh0
            shingle_cache[skey] = (s_sets, h_arrs, t_sh)
            exact_pairs, exact_meta = compute_exact_all_pairs_jaccard(s_sets, min_threshold=min_tau)
            exact_meta["shingle_time_sec"] = round(t_sh, 4)
            exact_cache[skey] = (exact_pairs, exact_meta)

        s_sets, h_arrs, t_sh = shingle_cache[skey]
        exact_pairs, exact_meta = exact_cache[skey]

        # Run MinHash + LSH + exact Jaccard rescoring on candidates with memory tracking
        tracemalloc.start()
        t_mh0 = time.perf_counter()
        sigs, valid = compute_minhash_signatures(
            h_arrs, num_perm=cfg.num_perm, random_state=cfg.random_state
        )
        t_mh = time.perf_counter() - t_mh0

        t_lsh0 = time.perf_counter()
        candidates, diag = lsh_candidate_pairs(
            sigs, valid, num_bands=cfg.num_bands, max_bucket_size=cfg.max_bucket_size
        )
        t_lsh = time.perf_counter() - t_lsh0

        t_res0 = time.perf_counter()
        cand_scores: dict[tuple[int, int], float] = {
            (i, j): exact_jaccard(s_sets[i], s_sets[j]) for (i, j) in candidates
        }
        t_res = time.perf_counter() - t_res0
        _, lsh_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        lsh_total_sec = t_sh + t_mh + t_lsh + t_res
        exact_total_sec = t_sh + exact_meta["exact_time_sec"]
        config_id = (
            f"{cfg.shingle_type}{cfg.shingle_size}_p{cfg.num_perm}_b{cfg.num_bands}_r{cfg.rows_per_band}"
        )

        # Evaluate at every target threshold
        for tau in thresholds:
            gt_set = {pair for pair, score in exact_pairs.items() if score >= tau}
            rescored_set = {pair for pair, score in cand_scores.items() if score >= tau}

            n_gt = len(gt_set)
            n_cand = len(candidates)
            tp = len(gt_set & rescored_set)
            fn = n_gt - tp
            # False positives before rescoring = candidates that are not true positives at threshold tau
            cand_fp = len(candidates - gt_set)
            # False positives after exact rescoring (should always be 0!)
            post_rescore_fp = len(rescored_set - gt_set)

            recall = float(tp / n_gt) if n_gt > 0 else float("nan")
            miss_rate = float(fn / n_gt) if n_gt > 0 else float("nan")
            cand_prec = float(tp / n_cand) if n_cand > 0 else float("nan")
            cand_fp_rate = float(cand_fp / n_cand) if n_cand > 0 else 0.0
            post_prec = float(tp / len(rescored_set)) if rescored_set else float("nan")
            cand_reduction = float(1.0 - n_cand / total_pairs) if total_pairs > 0 else 0.0
            speedup = float(exact_total_sec / lsh_total_sec) if lsh_total_sec > 0 else float("nan")

            audit_rows.append(
                {
                    "config_id": config_id,
                    "shingle_type": cfg.shingle_type,
                    "shingle_size": cfg.shingle_size,
                    "num_perm": cfg.num_perm,
                    "num_bands": cfg.num_bands,
                    "rows_per_band": cfg.rows_per_band,
                    "inflection_tau": round(cfg.inflection_threshold, 4),
                    "threshold": float(tau),
                    "n_docs": int(n_docs),
                    "total_possible_pairs": int(total_pairs),
                    "exact_true_pairs": int(n_gt),
                    "lsh_candidates": int(n_cand),
                    "tp_after_rescore": int(tp),
                    "missed_fn": int(fn),
                    "candidate_fp_before_rescore": int(cand_fp),
                    "fp_after_rescore": int(post_rescore_fp),
                    "recall": recall,
                    "miss_rate": miss_rate,
                    "candidate_precision_before_rescore": cand_prec,
                    "candidate_fp_rate_before_rescore": cand_fp_rate,
                    "precision_after_rescore": post_prec,
                    "candidate_reduction_ratio": cand_reduction,
                    "buckets_skipped_oversized": int(diag["n_buckets_skipped_oversized"]),
                    "exact_total_sec": round(exact_total_sec, 4),
                    "lsh_shingle_sec": round(t_sh, 4),
                    "lsh_minhash_sec": round(t_mh, 4),
                    "lsh_bucketing_sec": round(t_lsh, 4),
                    "lsh_rescore_sec": round(t_res, 4),
                    "lsh_total_sec": round(lsh_total_sec, 4),
                    "speedup_vs_exact": round(speedup, 3),
                    "exact_peak_py_mb": exact_meta["exact_peak_py_mb"],
                    "lsh_peak_py_mb": round(lsh_peak_bytes / (1024 * 1024), 2),
                }
            )

        # Empirical vs theoretical S-curve by Jaccard bin
        for lo, hi in bin_edges:
            bin_pairs = [pair for pair, score in exact_pairs.items() if lo <= score < hi]
            mid = min(0.95, (lo + min(hi, 1.0)) / 2.0)
            captured = sum(1 for pair in bin_pairs if pair in candidates)
            scurve_rows.append(
                {
                    "config_id": config_id,
                    "num_perm": cfg.num_perm,
                    "num_bands": cfg.num_bands,
                    "rows_per_band": cfg.rows_per_band,
                    "jaccard_bin": f"[{lo:.1f}, {min(hi, 1.0):.1f})",
                    "bin_midpoint": round(mid, 2),
                    "exact_pairs_in_bin": int(len(bin_pairs)),
                    "lsh_captured_in_bin": int(captured),
                    "empirical_capture_rate": (
                        float(captured / len(bin_pairs)) if bin_pairs else float("nan")
                    ),
                    "theoretical_s_curve": round(cfg.theoretical_candidate_prob(mid), 4),
                }
            )

    audit_df = pd.DataFrame(audit_rows)
    scurve_df = pd.DataFrame(scurve_rows)
    meta_out = {f"{k[0]}{k[1]}_min{k[2]}": v[1] for k, v in exact_cache.items()}
    return audit_df, scurve_df, meta_out


def benchmark_lsh_vs_exact_scaling(
    train_df: pd.DataFrame,
    config: LshConfig,
    sample_sizes: Sequence[int] = (500, 1000, 2000, 4000, 8000),
    exact_max_n: int = 4000,
    preprocess_config: PreprocessConfig | None = None,
) -> pd.DataFrame:
    """
    Measure empirical runtime & candidate reduction scaling as N increases (Train-only).
    Runs Exact All-Pairs up to `exact_max_n` to avoid O(N^2) OOM on large N.
    """
    rows: list[dict[str, Any]] = []
    for n in sample_sizes:
        if n > len(train_df):
            continue
        samp = select_audit_sample(train_df, sample_size=n, strategy="product_cluster")
        texts_clean = (
            samp["text_clean"].fillna("").astype(str).tolist()
            if "text_clean" in samp.columns
            else [clean_text(t, preprocess_config) if isinstance(t, str) else "" for t in samp["text"].tolist()]
        )

        t_sh0 = time.perf_counter()
        s_sets, h_arrs = build_shingle_sets(
            texts_clean,
            shingle_type=config.shingle_type,
            shingle_size=config.shingle_size,
            min_shingles=config.min_shingles,
        )
        t_sh = time.perf_counter() - t_sh0

        t_mh0 = time.perf_counter()
        sigs, valid = compute_minhash_signatures(
            h_arrs, num_perm=config.num_perm, random_state=config.random_state
        )
        t_mh = time.perf_counter() - t_mh0

        t_lsh0 = time.perf_counter()
        cands, diag = lsh_candidate_pairs(
            sigs, valid, num_bands=config.num_bands, max_bucket_size=config.max_bucket_size
        )
        t_lsh = time.perf_counter() - t_lsh0

        t_res0 = time.perf_counter()
        n_rescored = sum(
            1 for (i, j) in cands if exact_jaccard(s_sets[i], s_sets[j]) >= config.jaccard_threshold
        )
        t_res = time.perf_counter() - t_res0
        lsh_total = t_sh + t_mh + t_lsh + t_res

        exact_total = float("nan")
        exact_pairs_cnt: int | None = None
        speedup = float("nan")
        if n <= exact_max_n:
            ep, emeta = compute_exact_all_pairs_jaccard(s_sets, min_threshold=config.jaccard_threshold)
            exact_total = round(t_sh + emeta["exact_time_sec"], 4)
            exact_pairs_cnt = len(ep)
            speedup = round(exact_total / lsh_total, 3) if lsh_total > 0 else float("nan")

        total_pairs = n * (n - 1) // 2
        rows.append(
            {
                "n_docs": int(n),
                "total_possible_pairs": int(total_pairs),
                "lsh_candidates": int(len(cands)),
                "candidate_reduction_ratio": round(1.0 - len(cands) / max(total_pairs, 1), 6),
                "lsh_rescored_pairs": int(n_rescored),
                "exact_pairs": exact_pairs_cnt,
                "lsh_total_sec": round(lsh_total, 4),
                "exact_total_sec": exact_total,
                "speedup_vs_exact": speedup,
                "buckets_skipped": int(diag["n_buckets_skipped_oversized"]),
            }
        )

    return pd.DataFrame(rows)
