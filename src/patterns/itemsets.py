"""P3: tổ hợp thuộc tính phổ biến (đặc trưng, không nhãn) và luật kết hợp dẫn tới "bị lọc" (phân tích, có nhãn).

    r = load_reviews()
    ext = PatternExtractor().fit(r[r["split"] == "train"])
    pat = ext.transform(r)                                  # cột pat_*, đưa vào mô hình được

    rules = class_rules(items_train, y_train, min_count=250)     # CHỈ để phân tích ở bước 4

Khai phá bằng FP-Growth của mlxtend trên bảng one-hot của `attributes.review_items`. Đếm lại support của một tổ hợp trên
bảng khác bằng bitset: mỗi mục là một dãy bit, tổ hợp là phép AND, support là số bit 1.
"""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd

from .attributes import review_items

# Mô tả dùng luôn cho báo cáo. "Tổ hợp" = tập phổ biến đóng có từ 2 thuộc tính, tìm trên Train.
FEATURES: dict[str, str] = {
    "pat_n_frequent": "Số tổ hợp phổ biến mà review khớp",
    "pat_max_support": "Support cao nhất trong các tổ hợp khớp",
    "pat_fpof": "Tổng support các tổ hợp khớp chia cho số tổ hợp (FPOF, thấp = khác số đông)",
    "pat_max_len": "Số thuộc tính của tổ hợp dài nhất mà review khớp",
    "pat_max_lift": "Lift cao nhất trong các tổ hợp khớp",
    "pat_min_pair_lift": "Lift của cặp thuộc tính ít đi cùng nhau nhất trong review",
}


def pack(items: pd.DataFrame) -> np.ndarray:
    """Mỗi mục thành một dãy bit theo dòng: mảng (số mục, số dòng / 8)."""
    return np.packbits(items.to_numpy(dtype=bool).T, axis=1)


def cover(bits: np.ndarray, itemset) -> np.ndarray:
    return np.bitwise_and.reduce(bits[list(itemset)], axis=0)


def count(bits: np.ndarray, itemset) -> int:
    return int(np.bitwise_count(cover(bits, itemset)).sum())


def frequent_itemsets(items: pd.DataFrame, min_count: int, max_len: int | None = None) -> dict[frozenset, int]:
    """{tổ hợp (chỉ số cột): số dòng chứa nó} cho mọi tổ hợp có ít nhất `min_count` dòng."""
    from mlxtend.frequent_patterns import fpgrowth
    n = len(items)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = fpgrowth(items, min_support=(min_count - 0.5) / n, max_len=max_len)
    return {frozenset(s): round(p * n) for s, p in zip(f["itemsets"], f["support"])}


def closed_only(found: dict[frozenset, int]) -> dict[frozenset, int]:
    """Bỏ tổ hợp mà thêm một mục nữa vẫn khớp đúng những dòng đó, ví dụ "1 review" và "1 review + ngày đầu"."""
    redundant = {s - {e} for s, c in found.items() for e in s if found.get(s - {e}) == c}
    return {s: c for s, c in found.items() if s not in redundant}


class PatternExtractor:
    def __init__(self, min_support: float = 0.05):
        self.min_support = min_support

    def fit(self, train: pd.DataFrame, items: pd.DataFrame | None = None) -> "PatternExtractor":
        """Chỉ nhận review thuộc Train: có cột `split` mà lẫn tập khác thì báo lỗi."""
        if "split" in train.columns and not (train["split"] == "train").all():
            raise ValueError("PatternExtractor.fit chỉ nhận review thuộc Train")
        items = review_items(train) if items is None else items
        n, single = len(items), items.to_numpy(dtype=bool).mean(axis=0)
        self.items_ = list(items.columns)
        found = closed_only(frequent_itemsets(items, int(np.ceil(self.min_support * n))))
        self.patterns_ = [(tuple(sorted(s)), c / n, c / n / float(np.prod(single[list(s)])))
                          for s, c in found.items() if len(s) >= 2]
        self.patterns_.sort(key=lambda p: (-p[1], p[0]))
        bits = pack(items)
        attr = [c.split("=")[0] for c in self.items_]
        # Cặp chưa từng gặp ở Train có lift 0. Hai giá trị của cùng một thuộc tính không bao giờ đi cùng nhau nên bỏ qua.
        self.pair_lift_ = {(i, j): count(bits, (i, j)) / n / (single[i] * single[j]) if single[i] * single[j] else 0.0
                           for i, j in combinations(range(len(attr)), 2) if attr[i] != attr[j]}
        return self

    def transform(self, reviews: pd.DataFrame, items: pd.DataFrame | None = None) -> pd.DataFrame:
        items = review_items(reviews) if items is None else items
        if list(items.columns) != self.items_:
            raise ValueError("bảng mục khác với lúc fit")
        bits, n = pack(items), len(items)
        f = {c: np.zeros(n) for c in FEATURES}
        for s, sup, lift in self.patterns_:
            hit = np.flatnonzero(np.unpackbits(cover(bits, s), count=n))
            f["pat_n_frequent"][hit] += 1
            f["pat_fpof"][hit] += sup / len(self.patterns_)
            for c, v in (("pat_max_support", sup), ("pat_max_len", len(s)), ("pat_max_lift", lift)):
                f[c][hit] = np.maximum(f[c][hit], v)
        f["pat_min_pair_lift"][:] = np.inf
        for s, lift in self.pair_lift_.items():
            hit = np.flatnonzero(np.unpackbits(cover(bits, s), count=n))
            f["pat_min_pair_lift"][hit] = np.minimum(f["pat_min_pair_lift"][hit], lift)
        out = pd.DataFrame(f).astype(np.float32)
        out.insert(0, "review_id", reviews["review_id"].to_numpy())
        return out


def class_rules(items: pd.DataFrame, y: np.ndarray, target: int = 1, min_count: int = 250,
                max_len: int | None = 5) -> pd.DataFrame:
    """Mọi luật "tổ hợp X => nhãn = target" có ít nhất `min_count` review đúng cả hai vế. Có đọc nhãn: chỉ để phân tích.

    Tìm tập phổ biến ngay trong các review có nhãn target (ít dòng nên nhanh), rồi đếm X trên toàn bảng để có confidence.
    `best_shorter` là confidence cao nhất của các luật ngắn hơn nằm trong X, kể cả luật rỗng (tỷ lệ chung). Luật dài chỉ
    đáng giữ khi hơn hẳn mức đó, nếu không các thuộc tính thêm vào chỉ làm luật dài ra.
    """
    y = np.asarray(y).astype(int)
    hits = frequent_itemsets(items[y == target], min_count, max_len)
    bits, n, base = pack(items), len(items), float((y == target).mean())
    conf, best, rows = {frozenset(): base}, {}, []
    for s in sorted(hits, key=len):
        n_x = count(bits, s)
        conf[s] = hits[s] / n_x
        best[s] = max(max(conf[s - {e}], best.get(s - {e}, base)) for e in s)
        rows.append({"itemset": tuple(sorted(s)), "length": len(s), "n": n_x, "n_target": hits[s],
                     "support": hits[s] / n, "confidence": conf[s], "lift": conf[s] / base, "best_shorter": best[s]})
    out = pd.DataFrame(rows, columns=["itemset", "length", "n", "n_target", "support", "confidence", "lift",
                                      "best_shorter"])
    return out.sort_values(["confidence", "n_target", "itemset"], ascending=[False, False, True], ignore_index=True)


def apply_rules(rules: pd.DataFrame, items: pd.DataFrame, y: np.ndarray, target: int = 1) -> pd.DataFrame:
    """Đo lại các luật đã có trên bảng khác (Validation): n, n_target, support, confidence, lift."""
    y = np.asarray(y).astype(int) == target
    bits, hit = pack(items), np.packbits(y)
    n = np.array([count(bits, s) for s in rules["itemset"]], dtype=float)
    k = np.array([int(np.bitwise_count(cover(bits, s) & hit).sum()) for s in rules["itemset"]], dtype=float)
    conf = np.divide(k, n, out=np.full(len(n), np.nan), where=n > 0)
    return pd.DataFrame({"n": n.astype(int), "n_target": k.astype(int), "support": k / len(items), "confidence": conf,
                         "lift": conf / y.mean()}, index=rules.index)


def rule_score(rules: pd.DataFrame, items: pd.DataFrame, base: float) -> np.ndarray:
    """Điểm của review = confidence (trên Train) của luật mạnh nhất mà nó khớp, không khớp luật nào thì bằng `base`."""
    bits, score = pack(items), np.full(len(items), base)
    for s, c in zip(rules["itemset"], rules["confidence"]):
        hit = np.flatnonzero(np.unpackbits(cover(bits, s), count=len(items)))
        score[hit] = np.maximum(score[hit], c)
    return score


def select_rules(rules: pd.DataFrame, items: pd.DataFrame, min_gain: float = 0.01) -> pd.DataFrame:
    """Lọc luật thừa: bỏ luật không hơn mọi luật ngắn hơn nằm trong nó ít nhất `min_gain` confidence, và chỉ giữ một luật
    khi nhiều luật khớp đúng cùng những review ("user có 1 review" và "review khác của user: chưa có")."""
    r = rules[rules["confidence"] - rules["best_shorter"] >= min_gain]
    bits = pack(items)
    r = r.assign(cover=[cover(bits, s).tobytes() for s in r["itemset"]]).sort_values(["length", "itemset"])
    return r.drop_duplicates("cover").drop(columns="cover").sort_index().reset_index(drop=True)
