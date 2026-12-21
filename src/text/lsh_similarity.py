"""Shingle và Jaccard chính xác: hằng số băm của near_duplicates.py, và bản tính trực tiếp để test đối chiếu."""
from __future__ import annotations

# 31-bit Mersenne prime so (a * x + b) fits strictly inside uint64 (< 2^63) with zero overflow.
MERSENNE_PRIME: int = (1 << 31) - 1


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


def exact_jaccard(set_a: frozenset[str], set_b: frozenset[str]) -> float:
    """Compute exact Jaccard similarity |A ∩ B| / |A ∪ B|."""
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    if inter == 0:
        return 0.0
    union = len(set_a) + len(set_b) - inter
    return float(inter / union) if union > 0 else 0.0
