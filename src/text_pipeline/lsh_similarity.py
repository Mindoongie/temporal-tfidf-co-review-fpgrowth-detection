"""MinHash + Banded LSH near-duplicate detection, exact rescoring, and causal GCS (TV3)."""

from __future__ import annotations

import bisect
import hashlib
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer

from .preprocess import PreprocessConfig, clean_text

# 31-bit Mersenne prime so (a * x + b) fits strictly inside uint64 (< 2^63) with zero overflow.
MERSENNE_PRIME: int = (1 << 31) - 1


@dataclass(frozen=True)
class LshConfig:
    """Configuration for MinHash + Banded LSH and exact rescoring."""

    shingle_type: str = "word"  # "word" | "char_wb"
    shingle_size: int = 3
    min_shingles: int = 3
    num_perm: int = 128
    num_bands: int = 32
    jaccard_threshold: float = 0.5
    cosine_threshold: float | None = None
    max_bucket_size: int = 200
    different_user_only: bool = False
    same_product_only: bool = False
    random_state: int = 42

    def __post_init__(self) -> None:
        if self.shingle_type not in {"word", "char_wb"}:
            raise ValueError(f"shingle_type must be 'word' or 'char_wb', got {self.shingle_type!r}")
        if self.shingle_size < 1:
            raise ValueError(f"shingle_size must be >= 1, got {self.shingle_size}")
        if self.min_shingles < 1:
            raise ValueError(f"min_shingles must be >= 1, got {self.min_shingles}")
        if self.num_perm < 1 or self.num_bands < 1:
            raise ValueError("num_perm and num_bands must be >= 1")
        if self.num_perm % self.num_bands != 0:
            raise ValueError(
                f"num_perm ({self.num_perm}) must be divisible by num_bands ({self.num_bands})"
            )
        if not (0.0 < self.jaccard_threshold <= 1.0):
            raise ValueError(f"jaccard_threshold must be in (0, 1], got {self.jaccard_threshold}")
        if self.cosine_threshold is not None and not (0.0 < self.cosine_threshold <= 1.0):
            raise ValueError(f"cosine_threshold must be in (0, 1], got {self.cosine_threshold}")

    @property
    def rows_per_band(self) -> int:
        return self.num_perm // self.num_bands

    @property
    def inflection_threshold(self) -> float:
        """Theoretical LSH S-curve threshold approx (1 / b)^(1 / r)."""
        return float((1.0 / self.num_bands) ** (1.0 / self.rows_per_band))

    def theoretical_candidate_prob(self, jaccard: float) -> float:
        """Theoretical probability 1 - (1 - s^r)^b that a pair with Jaccard s shares >= 1 band."""
        s = float(np.clip(jaccard, 0.0, 1.0))
        return float(1.0 - (1.0 - (s ** self.rows_per_band)) ** self.num_bands)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "LshConfig":
        if not data:
            return cls()
        return cls(
            shingle_type=str(data.get("shingle_type", "word")),
            shingle_size=int(data.get("shingle_size", 3)),
            min_shingles=int(data.get("min_shingles", 3)),
            num_perm=int(data.get("num_perm", 128)),
            num_bands=int(data.get("num_bands", 32)),
            jaccard_threshold=float(data.get("jaccard_threshold", 0.5)),
            cosine_threshold=(
                None if data.get("cosine_threshold") is None else float(data["cosine_threshold"])
            ),
            max_bucket_size=int(data.get("max_bucket_size", 200)),
            different_user_only=bool(data.get("different_user_only", False)),
            same_product_only=bool(data.get("same_product_only", False)),
            random_state=int(data.get("random_state", 42)),
        )


def _hash_shingle_31bit(shingle: str) -> int:
    """Deterministic 31-bit hash in [0, MERSENNE_PRIME - 1] independent of PYTHONHASHSEED."""
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % MERSENNE_PRIME


def extract_shingles(
    text_clean: str,
    shingle_type: str = "word",
    shingle_size: int = 3,
) -> frozenset[str]:
    """Extract unique word k-shingles or character k-shingles (with word boundary padding)."""
    if not text_clean:
        return frozenset()
    if shingle_type == "word":
        tokens = text_clean.split()
        if len(tokens) < shingle_size:
            return frozenset()
        return frozenset(
            " ".join(tokens[i : i + shingle_size])
            for i in range(len(tokens) - shingle_size + 1)
        )
    if shingle_type == "char_wb":
        tokens = text_clean.split()
        shingles: set[str] = set()
        for tok in tokens:
            padded = f" {tok} "
            if len(padded) >= shingle_size:
                for i in range(len(padded) - shingle_size + 1):
                    shingles.add(padded[i : i + shingle_size])
        return frozenset(shingles)
    raise ValueError(f"Unsupported shingle_type: {shingle_type!r}")


def build_shingle_sets(
    texts_clean: Sequence[str],
    shingle_type: str = "word",
    shingle_size: int = 3,
    min_shingles: int = 3,
) -> tuple[list[frozenset[str]], list[np.ndarray]]:
    """Build both string shingle sets (for exact Jaccard) and hashed uint64 arrays (for MinHash)."""
    shingle_sets: list[frozenset[str]] = []
    hashed_arrays: list[np.ndarray] = []
    hash_cache: dict[str, int] = {}

    for txt in texts_clean:
        s_set = extract_shingles(txt, shingle_type=shingle_type, shingle_size=shingle_size)
        if len(s_set) < min_shingles:
            shingle_sets.append(frozenset())
            hashed_arrays.append(np.empty(0, dtype=np.uint64))
            continue
        shingle_sets.append(s_set)
        arr = np.empty(len(s_set), dtype=np.uint64)
        for idx, sh in enumerate(s_set):
            h = hash_cache.get(sh)
            if h is None:
                h = _hash_shingle_31bit(sh)
                hash_cache[sh] = h
            arr[idx] = h
        hashed_arrays.append(arr)
    return shingle_sets, hashed_arrays


def exact_jaccard(set_a: frozenset[str], set_b: frozenset[str]) -> float:
    """Compute exact Jaccard similarity |A ∩ B| / |A ∪ B|."""
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    if inter == 0:
        return 0.0
    union = len(set_a) + len(set_b) - inter
    return float(inter / union) if union > 0 else 0.0


def compute_minhash_signatures(
    hashed_shingles: Sequence[np.ndarray],
    num_perm: int = 128,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute vectorized MinHash signatures of shape (N, num_perm) using universal hashing:
        h_k(x) = (a_k * x + b_k) mod MERSENNE_PRIME
    Returns (signatures_uint32, valid_mask_bool).
    """
    n_docs = len(hashed_shingles)
    rng = np.random.default_rng(random_state)
    a = rng.integers(1, MERSENNE_PRIME, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, MERSENNE_PRIME, size=num_perm, dtype=np.uint64)

    sigs = np.full((n_docs, num_perm), MERSENNE_PRIME, dtype=np.uint32)
    valid = np.zeros(n_docs, dtype=bool)
    p = np.uint64(MERSENNE_PRIME)

    for i, arr in enumerate(hashed_shingles):
        if arr.size == 0:
            continue
        # (M, 1) * (1, K) + (1, K) mod P -> min along axis 0
        hashes = (arr[:, None] * a[None, :] + b[None, :]) % p
        sigs[i] = hashes.min(axis=0).astype(np.uint32)
        valid[i] = True

    return sigs, valid


def lsh_candidate_pairs(
    signatures: np.ndarray,
    valid_mask: np.ndarray,
    num_bands: int,
    max_bucket_size: int = 200,
) -> tuple[set[tuple[int, int]], dict[str, Any]]:
    """
    Find candidate pairs sharing at least one identical LSH band.
    Skips oversized buckets (> max_bucket_size) to prevent quadratic explosion on generic spam templates.
    """
    n_docs, num_perm = signatures.shape
    if num_perm % num_bands != 0:
        raise ValueError(f"num_perm ({num_perm}) not divisible by num_bands ({num_bands})")
    r = num_perm // num_bands

    candidates: set[tuple[int, int]] = set()
    n_buckets_nonempty = 0
    n_buckets_skipped = 0
    max_bucket_observed = 0
    valid_indices = np.flatnonzero(valid_mask)

    for band in range(num_bands):
        band_slice = np.ascontiguousarray(signatures[:, band * r : (band + 1) * r])
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for i in valid_indices:
            buckets[band_slice[i].tobytes()].append(int(i))

        for members in buckets.values():
            size = len(members)
            if size < 2:
                continue
            n_buckets_nonempty += 1
            if size > max_bucket_observed:
                max_bucket_observed = size
            if max_bucket_size > 0 and size > max_bucket_size:
                n_buckets_skipped += 1
                continue
            for i, j in combinations(members, 2):
                candidates.add((i, j) if i < j else (j, i))

    diagnostics = {
        "n_docs": int(n_docs),
        "n_valid_docs": int(valid_mask.sum()),
        "num_bands": int(num_bands),
        "rows_per_band": int(r),
        "n_candidates": int(len(candidates)),
        "n_buckets_with_collisions": int(n_buckets_nonempty),
        "n_buckets_skipped_oversized": int(n_buckets_skipped),
        "max_bucket_observed": int(max_bucket_observed),
    }
    return candidates, diagnostics


def _build_tfidf_matrix(
    texts_clean: Sequence[str],
    vectorizer: TfidfVectorizer | HashingVectorizer | None = None,
) -> sparse.csr_matrix:
    """Transform cleaned texts to L2-normalized sparse vectors for exact cosine rescoring."""
    if vectorizer is not None:
        return vectorizer.transform(texts_clean).tocsr()
    # Fit-free HashingVectorizer guarantees zero future/Val/Test leakage when no Train vectorizer is passed.
    hv = HashingVectorizer(
        ngram_range=(1, 2),
        n_features=2**18,
        alternate_sign=False,
        norm="l2",
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
    )
    return hv.transform(texts_clean).tocsr()


def rescore_candidate_pairs(
    candidates: Sequence[tuple[int, int]] | set[tuple[int, int]],
    shingle_sets: Sequence[frozenset[str]],
    tfidf_matrix: sparse.csr_matrix,
    df: pd.DataFrame,
    jaccard_threshold: float = 0.5,
    cosine_threshold: float | None = None,
    different_user_only: bool = False,
    same_product_only: bool = False,
) -> pd.DataFrame:
    """
    Compute exact Shingle Jaccard and exact TF-IDF Cosine on every LSH candidate pair,
    filtering out false positives below threshold.
    """
    cols = [
        "idx_1",
        "idx_2",
        "review_id_1",
        "review_id_2",
        "user_id_1",
        "user_id_2",
        "product_id_1",
        "product_id_2",
        "same_user",
        "same_product",
        "exact_jaccard",
        "exact_tfidf_cosine",
    ]
    if not candidates:
        return pd.DataFrame(columns=cols)

    review_ids = df["review_id"].astype(str).tolist()
    user_ids = df["user_id"].astype(str).tolist()
    product_ids = df["product_id"].astype(str).tolist()

    rows: list[dict[str, Any]] = []
    for i, j in sorted(candidates):
        same_u = user_ids[i] == user_ids[j]
        same_p = product_ids[i] == product_ids[j]
        if different_user_only and same_u:
            continue
        if same_product_only and not same_p:
            continue

        jacc = exact_jaccard(shingle_sets[i], shingle_sets[j])
        if jacc < jaccard_threshold:
            continue

        cos = float(tfidf_matrix[i].multiply(tfidf_matrix[j]).sum())
        if cosine_threshold is not None and cos < cosine_threshold:
            continue

        rows.append(
            {
                "idx_1": int(i),
                "idx_2": int(j),
                "review_id_1": review_ids[i],
                "review_id_2": review_ids[j],
                "user_id_1": user_ids[i],
                "user_id_2": user_ids[j],
                "product_id_1": product_ids[i],
                "product_id_2": product_ids[j],
                "same_user": int(same_u),
                "same_product": int(same_p),
                "exact_jaccard": float(jacc),
                "exact_tfidf_cosine": float(cos),
            }
        )

    out = pd.DataFrame(rows, columns=cols)
    if not out.empty:
        out = out.sort_values(
            ["exact_jaccard", "exact_tfidf_cosine", "review_id_1", "review_id_2"],
            ascending=[False, False, True, True],
        ).reset_index(drop=True)
    return out


def find_near_duplicate_pairs_lsh(
    df: pd.DataFrame,
    config: LshConfig | None = None,
    preprocess_config: PreprocessConfig | None = None,
    tfidf_vectorizer: TfidfVectorizer | HashingVectorizer | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    End-to-end MinHash + LSH + exact rescoring on an observed DataFrame (no labels used).
    Returns (rescored_pairs_df, timing_and_diagnostics).
    """
    cfg = config or LshConfig()
    if "text_clean" in df.columns:
        texts_clean = df["text_clean"].fillna("").astype(str).tolist()
    elif "text" in df.columns:
        texts_clean = [
            clean_text(t, preprocess_config) if isinstance(t, str) else ""
            for t in df["text"].tolist()
        ]
    else:
        raise ValueError("Input DataFrame must contain 'text_clean' or 'text'")

    t0 = time.perf_counter()
    shingle_sets, hashed_arrays = build_shingle_sets(
        texts_clean,
        shingle_type=cfg.shingle_type,
        shingle_size=cfg.shingle_size,
        min_shingles=cfg.min_shingles,
    )
    t_shingle = time.perf_counter() - t0

    t1 = time.perf_counter()
    sigs, valid = compute_minhash_signatures(
        hashed_arrays, num_perm=cfg.num_perm, random_state=cfg.random_state
    )
    t_minhash = time.perf_counter() - t1

    t2 = time.perf_counter()
    candidates, diag = lsh_candidate_pairs(
        sigs, valid, num_bands=cfg.num_bands, max_bucket_size=cfg.max_bucket_size
    )
    t_lsh = time.perf_counter() - t2

    t3 = time.perf_counter()
    X_tfidf = _build_tfidf_matrix(texts_clean, vectorizer=tfidf_vectorizer)
    pairs_df = rescore_candidate_pairs(
        candidates,
        shingle_sets,
        X_tfidf,
        df,
        jaccard_threshold=cfg.jaccard_threshold,
        cosine_threshold=cfg.cosine_threshold,
        different_user_only=cfg.different_user_only,
        same_product_only=cfg.same_product_only,
    )
    t_rescore = time.perf_counter() - t3

    summary = {
        **diag,
        "shingle_type": cfg.shingle_type,
        "shingle_size": cfg.shingle_size,
        "min_shingles": cfg.min_shingles,
        "num_perm": cfg.num_perm,
        "jaccard_threshold": cfg.jaccard_threshold,
        "cosine_threshold": cfg.cosine_threshold,
        "inflection_threshold": round(cfg.inflection_threshold, 4),
        "n_rescored_pairs": int(len(pairs_df)),
        "candidate_false_positive_rate": (
            float(1.0 - len(pairs_df) / len(candidates)) if candidates else 0.0
        ),
        "timing_sec": {
            "shingle": round(t_shingle, 4),
            "minhash": round(t_minhash, 4),
            "lsh_bucketing": round(t_lsh, 4),
            "exact_rescore": round(t_rescore, 4),
            "total": round(t_shingle + t_minhash + t_lsh + t_rescore, 4),
        },
    }
    return pairs_df, summary


# --------------------------------------------------------------------------- Causal GCS (TV3)
OFFICIAL_GCS_COLUMNS = [
    "gcs_has_group",
    "gcs_max_group_sim",
    "gcs_mean_group_sim",
    "gcs_max_sim_to_members",
    "gcs_mean_sim_to_members",
    "gcs_max_jaccard_to_members",
    "gcs_n_member_reviews",
]


def _naive_ts(val: Any) -> pd.Timestamp:
    ts = pd.Timestamp(val)
    return ts.tz_localize(None) if ts.tzinfo is not None else ts


def compute_official_gcs_features(
    reviews: pd.DataFrame,
    versions: list[dict[str, Any]],
    freq: str = "W",
    shingle_type: str = "word",
    shingle_size: int = 3,
    tfidf_vectorizer: TfidfVectorizer | HashingVectorizer | None = None,
) -> pd.DataFrame:
    """
    TV3 official causal Group Content Similarity (GCS) module.

    Contract matches TV1's `src/drm/stages/group_features.py`:
      - Never reads `label` or `label_raw`.
      - Batch decision point at end of period T_k (`freq='W'` default).
      - Uses only reviews with `timestamp <= mined_through` for group-level GCS and
        `timestamp <= T_k` for review-to-member exact Cosine & exact Shingle Jaccard.
      - Reviews without any assigned group receive 0.0 and `gcs_has_group = 0`.
    """
    r = reviews[["review_id", "user_id", "product_id", "timestamp", "text"]].sort_values(
        ["timestamp", "review_id"], kind="mergesort"
    ).reset_index(drop=True)
    r["timestamp"] = pd.to_datetime(r["timestamp"]).dt.tz_localize(None)

    out = pd.DataFrame(0.0, index=r.index, columns=OFFICIAL_GCS_COLUMNS, dtype=np.float32)
    out.insert(0, "review_id", r["review_id"].astype(str).values)
    if not versions or r.empty:
        return out

    by_gid: dict[str, list[tuple[pd.Timestamp, dict[str, Any]]]] = defaultdict(list)
    for v in versions:
        by_gid[str(v["group_id"])].append((_naive_ts(v["mined_through"]), v))
    for gid in by_gid:
        by_gid[gid].sort(key=lambda x: x[0])

    user_gids: dict[str, set[str]] = defaultdict(set)
    for gid, vs in by_gid.items():
        for _, v in vs:
            for u in v["user_ids"]:
                user_gids[str(u)].add(gid)

    texts_clean = [
        clean_text(t) if isinstance(t, str) else "" for t in r["text"].tolist()
    ]
    X = _build_tfidf_matrix(texts_clean, vectorizer=tfidf_vectorizer)
    shingle_sets = [
        extract_shingles(t, shingle_type=shingle_type, shingle_size=shingle_size)
        for t in texts_clean
    ]

    up_rows: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, (u, p) in enumerate(zip(r["user_id"].astype(str), r["product_id"].astype(str))):
        up_rows[(u, p)].append(i)

    ts = r["timestamp"].values
    # Match TV1's Sunday-anchored weekly / month-end cutoffs without external circular imports.
    period_end = r["timestamp"].dt.to_period(freq).dt.end_time.dt.normalize()
    decision = period_end.values

    gcs_cache: dict[tuple[str, pd.Timestamp], float] = {}

    def _group_gcs(gid: str, mt: pd.Timestamp, v: dict[str, Any]) -> float:
        key = (gid, mt)
        if key not in gcs_cache:
            mt64 = np.datetime64(mt)
            prod_sims: list[float] = []
            for p in v["product_ids"]:
                # Compare reviews by DISTINCT users in the group on shared product p observed <= mined_through.
                member_idxs: list[tuple[str, int]] = [
                    (str(u), j)
                    for u in v["user_ids"]
                    for j in up_rows.get((str(u), str(p)), [])
                    if ts[j] <= mt64
                ]
                if len(member_idxs) < 2:
                    continue
                idxs = [j for _, j in member_idxs]
                users = [u for u, _ in member_idxs]
                S = (X[idxs] @ X[idxs].T).toarray()
                cross_vals = [
                    float(S[a_i, b_i])
                    for a_i in range(len(idxs))
                    for b_i in range(a_i + 1, len(idxs))
                    if users[a_i] != users[b_i]
                ]
                if cross_vals:
                    prod_sims.append(float(np.mean(cross_vals)))
            gcs_cache[key] = float(np.mean(prod_sims)) if prod_sims else 0.0
        return gcs_cache[key]

    for i in range(len(r)):
        u = str(r.at[i, "user_id"])
        p = str(r.at[i, "product_id"])
        t_dec = pd.Timestamp(decision[i])
        assigned: list[tuple[str, pd.Timestamp, dict[str, Any]]] = []
        for gid in user_gids.get(u, ()):
            vs = by_gid[gid]
            k = bisect.bisect_right([m for m, _ in vs], t_dec) - 1
            if k < 0:
                continue
            mt, v = vs[k]
            if p in v["product_ids"]:
                assigned.append((gid, mt, v))
        if not assigned:
            continue

        group_sims = [_group_gcs(gid, mt, v) for gid, mt, v in assigned]
        others = sorted(
            {
                j
                for _, _, v in assigned
                for w in v["user_ids"]
                if str(w) != u
                for j in up_rows.get((str(w), p), [])
                if ts[j] <= decision[i] and j != i
            }
        )
        if others:
            cos_vec = np.asarray((X[others] @ X[i].T).toarray()).ravel()
            max_cos = float(cos_vec.max())
            mean_cos = float(cos_vec.mean())
            max_jacc = max(exact_jaccard(shingle_sets[i], shingle_sets[j]) for j in others)
        else:
            max_cos = 0.0
            mean_cos = 0.0
            max_jacc = 0.0

        out.loc[i, OFFICIAL_GCS_COLUMNS] = [
            1.0,
            float(max(group_sims)),
            float(np.mean(group_sims)),
            max_cos,
            mean_cos,
            float(max_jacc),
            float(len(others)),
        ]

    return out
