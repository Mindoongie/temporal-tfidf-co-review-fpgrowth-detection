"""P2: đặc trưng phong cách, TF-IDF và gần trùng, kèm kiểm rò rỉ."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.data.leakcheck import check_future_invariance, check_label_invariance, check_order_invariance
from src.data.mock import make_mock
from src.text.lsh_similarity import exact_jaccard, extract_shingles
from src.text.near_duplicates import near_duplicate_features, near_duplicate_pairs
from src.text.preprocess import clean_text
from src.text.text_features import STYLE, TextFeatureExtractor, style_features


@pytest.fixture(scope="module")
def reviews():
    return make_mock(n_users=300, n_products=30, n_reviews=900, n_groups=6, seed=3)["reviews"]


def _cutoffs(r):
    sundays = pd.date_range(r["timestamp"].min(), r["timestamp"].max(), freq="W-SUN")
    return [sundays[len(sundays) // 2], sundays[-5]]


def test_pairs_match_exact_jaccard(reviews):
    clean = [clean_text(t) for t in reviews["text"]]
    pairs = near_duplicate_pairs(reviews, clean)
    sets = [extract_shingles(t) for t in clean]
    got = {tuple(sorted(p)): s for *p, s in pairs[["i", "j", "jaccard"]].itertuples(index=False)}
    assert len(got) == len(pairs) > 20
    assert all(abs(exact_jaccard(sets[int(i)], sets[int(j)]) - s) < 1e-6 for (i, j), s in got.items())
    exact = {(i, j) for i, j in combinations(range(len(sets)), 2)
             if len(sets[i]) >= 3 and len(sets[j]) >= 3 and exact_jaccard(sets[i], sets[j]) >= 0.8}
    assert exact and exact <= set(got)                 # LSH không được sót cặp giống từ 0,8


def test_duplicate_is_only_seen_by_the_later_review():
    copy = "the quick brown fox jumps over the lazy dog near the river bank"
    r = pd.DataFrame({"review_id": list("abcd"), "user_id": ["u", "v", "u", "w"], "product_id": ["p"] * 4,
                      "timestamp": pd.to_datetime(["2014-01-01", "2014-02-05", "2014-03-05", "2014-03-05"]),
                      "text": [copy, copy, copy, "too short"]})
    f = near_duplicate_features(r, r["text"].tolist()).set_index("review_id")
    assert f["txt_dup_count"].tolist()[:3] == [0, 1, 2]
    assert f.loc["a", "txt_dup_max_sim"] == 0 and f.loc["b", "txt_dup_max_sim"] == 1
    assert f.loc["b", "txt_dup_max_sim_same_user"] == 0 and f.loc["c", "txt_dup_max_sim_same_user"] == 1
    assert f.loc["d"].isna().all()                     # dưới 3 shingle: không đủ để so


def test_large_bucket_stays_causal():
    """Hơn max_back bản sao cùng một xô: thêm bản sao về sau không được làm đổi đặc trưng của review cũ."""
    n, copy = 30, "this exact sentence is pasted again and again by many accounts"
    r = pd.DataFrame({"review_id": [f"r{i}" for i in range(n)], "user_id": [f"u{i}" for i in range(n)],
                      "product_id": "p", "timestamp": pd.date_range("2014-01-05", periods=n, freq="7D"), "text": copy})

    def fn(d):
        clean = d["text"].tolist()
        return near_duplicate_features(d, clean, near_duplicate_pairs(d, clean, max_back=5))
    check_future_invariance(fn, r, [r["timestamp"].iloc[10]])
    assert fn(r)["txt_dup_count"].iloc[-1] == 5


def test_style_hand_checked():
    raw = "I LOVE this place!! We\xa0 will not come back?"
    f = style_features([raw, ""], [clean_text(raw), ""]).iloc[0]
    assert f["txt_n_words"] == 9 and f["txt_n_exclaim"] == 2 and f["txt_n_question"] == 1
    assert f["txt_n_chars"] == len("I LOVE this place!! We will not come back?")
    assert f["txt_first_singular_ratio"] == pytest.approx(1 / 9) == f["txt_first_plural_ratio"]
    assert f["txt_negation_ratio"] == pytest.approx(1 / 9) == f["txt_allcaps_ratio"]
    assert not style_features([""], [""]).isna().any().any()


def test_character_ratios_same_for_ascii_and_accented_text():
    """Văn bản ASCII và có dấu đi hai nhánh code khác nhau, phải ra cùng một định nghĩa."""
    f = style_features(["ABcd 12", "ABcé 12"], ["abcd 12", "abc 12"])
    assert f["txt_upper_ratio"].tolist() == pytest.approx([2 / 4] * 2)
    assert f["txt_digit_ratio"].tolist() == pytest.approx([2 / 7] * 2)


def test_ratio_columns_stay_between_0_and_1(reviews):
    f = style_features(reviews["text"].tolist(), [clean_text(t) for t in reviews["text"]])
    ratios = f[[c for c in f if c.endswith("_ratio")]]
    assert len(ratios.columns) == 8 and ratios.min().min() >= 0 and ratios.max().max() <= 1


def test_full_table_no_leak(reviews):
    cut = reviews["timestamp"].quantile(0.7)
    ext = TextFeatureExtractor(n_terms=40, svd_components=8, vocab=300, min_df=2).fit(
        reviews[reviews["timestamp"] <= cut])
    full = ext.transform(reviews)
    assert all(c == "review_id" or c.startswith("txt_") for c in full) and set(STYLE) <= set(full)
    check_future_invariance(ext.transform, reviews, _cutoffs(reviews), full=full)
    check_label_invariance(ext.transform, reviews, full=full)
    check_order_invariance(ext.transform, reviews, full=full)


def test_fit_rejects_other_splits(reviews):
    with pytest.raises(ValueError, match="Train"):
        TextFeatureExtractor().fit(reviews.assign(split="val"))
