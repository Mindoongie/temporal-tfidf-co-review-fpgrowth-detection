"""P2: tìm review gần trùng trên toàn bộ YelpNYC bằng MinHash/LSH, và đặc trưng "đã có review nào giống chưa".

Cùng ý tưởng với lsh_similarity.py nhưng giữ shingle dạng số nguyên trong một mảng phẳng (354k review ≈ 42 triệu
shingle), nên chạy được trên máy ít RAM. Khác biệt quan trọng: khi một xô LSH quá lớn, mỗi review chỉ so với
`max_back` review gần nhất TRƯỚC nó, thay vì bỏ cả xô. Bỏ cả xô là rò rỉ: review tương lai làm xô vượt ngưỡng
thì đặc trưng của review cũ đổi theo.

Quy trình: shingle 3 từ -> chữ ký MinHash 128 số -> 32 băng × 4 dòng tạo cặp ứng viên -> tính Jaccard chính xác,
chỉ giữ cặp >= 0,5. LSH bắt được 87% số cặp có Jaccard đúng 0,5 và trên 99,9% số cặp từ 0,7.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

from .lsh_similarity import MERSENNE_PRIME

THRESHOLD = 0.5
FEATURES: dict[str, str] = {
    "txt_dup_max_sim": "Độ giống (Jaccard) cao nhất với một review khác đã có tới hết tuần; 0 nếu dưới 0,5",
    "txt_dup_count": "Số review khác đã có giống từ 0,5 trở lên",
    "txt_dup_max_sim_same_user": "Như trên, chỉ xét review khác của chính user",
    "txt_dup_max_sim_other_user": "Như trên, chỉ xét review của user khác",
}


def shingle_matrix(texts_clean: list[str], size: int = 3, min_shingles: int = 3,
                   chunk: int = 10_000) -> sparse.csr_matrix:
    """Ma trận nhị phân review × shingle (băm 31 bit). Review có ít hơn `min_shingles` shingle thành dòng rỗng."""
    hv = HashingVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(size, size), lowercase=False,
                           n_features=MERSENNE_PRIME, binary=True, norm=None, alternate_sign=False,
                           dtype=np.float32)
    idx, counts = [], []
    for a in range(0, len(texts_clean), chunk):
        M = hv.transform(texts_clean[a:a + chunk])
        M.sort_indices()
        n = np.diff(M.indptr)
        keep = n >= min_shingles
        idx.append(M.indices[np.repeat(keep, n)].astype(np.int32))
        counts.append(np.where(keep, n, 0))
    indptr = np.concatenate([[0], np.cumsum(np.concatenate(counts))]).astype(np.int64)
    indices = np.concatenate(idx)
    return sparse.csr_matrix((np.ones(len(indices), dtype=np.float32), indices, indptr),
                             shape=(len(texts_clean), MERSENNE_PRIME))


def minhash(S: sparse.csr_matrix, rows: np.ndarray, num_perm: int = 128, seed: int = 42,
            chunk: int = 2_000) -> np.ndarray:
    """Chữ ký MinHash (uint32) của các dòng không rỗng `rows`."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, MERSENNE_PRIME, num_perm, dtype=np.uint64)
    b = rng.integers(0, MERSENNE_PRIME, num_perm, dtype=np.uint64)
    sig = np.empty((len(rows), num_perm), dtype=np.uint32)
    for s in range(0, len(rows), chunk):
        M = S[rows[s:s + chunk]]
        x, start = M.indices.astype(np.uint64), M.indptr[:-1]
        for k in range(num_perm):
            sig[s:s + chunk, k] = np.minimum.reduceat((x * a[k] + b[k]) % np.uint64(MERSENNE_PRIME), start)
    return sig


def near_duplicate_pairs(reviews: pd.DataFrame, texts_clean: list[str], threshold: float = THRESHOLD,
                         num_bands: int = 32, num_perm: int = 128, max_back: int = 200) -> pd.DataFrame:
    """Các cặp review có Jaccard >= threshold: vị trí dòng `i`, `j` trong `reviews`, `jaccard`, `same_user`."""
    S = shingle_matrix(texts_clean)
    rows = np.flatnonzero(np.diff(S.indptr) > 0)
    day = pd.to_datetime(reviews["timestamp"]).dt.normalize()
    week = (day + pd.to_timedelta(6 - day.dt.dayofweek, unit="D")).to_numpy()
    # Thứ tự trong xô: theo tuần, cùng tuần thì theo nội dung. Không dùng review_id vì nó chứa nhãn.
    content = pd.util.hash_array(np.array(texts_clean, dtype=object)[rows])
    rows = rows[np.lexsort((content, week[rows]))]
    sig = minhash(S, rows, num_perm)
    r, n, found = num_perm // num_bands, len(rows), np.empty(0, dtype=np.int64)
    for band in range(num_bands):
        s = sig[:, band * r:(band + 1) * r].astype(np.uint64)
        key = np.zeros(n, dtype=np.uint64)
        for c in range(r):
            key = key * np.uint64(0x9E3779B97F4A7C15) + s[:, c] + np.uint64(1)
        order = np.argsort(key, kind="stable")             # trong xô vẫn giữ thứ tự thời gian
        key, new = key[order], []
        for back in range(1, max_back + 1):
            hit = np.flatnonzero(key[back:] == key[:-back])
            if not len(hit):
                break
            new.append(order[hit] * n + order[hit + back])
        if new:
            found = np.unique(np.concatenate([found, *new]))
    i, j = rows[found // n], rows[found % n]
    size, jac = np.diff(S.indptr), np.empty(len(i))
    for s in range(0, len(i), 20_000):
        a, b = i[s:s + 20_000], j[s:s + 20_000]
        both = np.asarray(S[a].multiply(S[b]).sum(axis=1)).ravel()
        jac[s:s + 20_000] = both / (size[a] + size[b] - both)
    user = pd.factorize(reviews["user_id"])[0]
    keep = jac >= threshold
    return pd.DataFrame({"i": i, "j": j, "jaccard": jac, "same_user": user[i] == user[j]})[keep].reset_index(drop=True)


def near_duplicate_features(reviews: pd.DataFrame, texts_clean: list[str],
                            pairs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Đặc trưng gần trùng, chỉ nhìn review đã có tới hết tuần. Review quá ngắn để so (dưới 5 từ) nhận NaN."""
    pairs = near_duplicate_pairs(reviews, texts_clean) if pairs is None else pairs
    day = pd.to_datetime(reviews["timestamp"]).dt.normalize()
    week = (day + pd.to_timedelta(6 - day.dt.dayofweek, unit="D")).to_numpy()
    both = pd.concat([pairs, pairs.rename(columns={"i": "j", "j": "i"})], ignore_index=True)
    seen = both[week[both["j"].to_numpy(dtype=int)] <= week[both["i"].to_numpy(dtype=int)]]
    n = len(reviews)
    top = lambda d: d.groupby("i")["jaccard"].max().reindex(range(n), fill_value=0.0).to_numpy()
    out = pd.DataFrame({
        "review_id": reviews["review_id"].to_numpy(), "txt_dup_max_sim": top(seen),
        "txt_dup_count": seen.groupby("i").size().reindex(range(n), fill_value=0).to_numpy(),
        "txt_dup_max_sim_same_user": top(seen[seen["same_user"]]),
        "txt_dup_max_sim_other_user": top(seen[~seen["same_user"]])})
    short = np.array([len(set(zip(w, w[1:], w[2:]))) < 3 for w in (t.split() for t in texts_clean)])
    out[list(FEATURES)] = out[list(FEATURES)].astype(np.float32)
    out.loc[short, list(FEATURES)] = np.nan
    return out
