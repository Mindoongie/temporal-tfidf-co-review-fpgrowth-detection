"""P2: bảng đặc trưng văn bản của từng review. Không dùng nhãn.

    r = load_reviews()
    ext = TextFeatureExtractor().fit(r[r["split"] == "train"])
    save_features(ext.transform(r), "text")

Ba nhóm cột:
  * phong cách (STYLE): độ dài, dấu câu, chữ hoa, ngôi xưng... chỉ đọc chính review đó;
  * gần trùng (near_duplicates.FEATURES): so với review đã có tới hết tuần;
  * nội dung: TF-IDF fit trên Train. `n_terms` > 0 giữ thẳng các từ phổ biến nhất (`txt_w_<từ>`),
    `svd_components` > 0 nén TF-IDF 20.000 từ thành vài chục chiều (`txt_svd_<k>`).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from . import near_duplicates
from .preprocess import clean_text, extract_surface_features

STYLE: dict[str, str] = {
    "txt_n_chars": "Số ký tự",
    "txt_n_words": "Số từ",
    "txt_n_sentences": "Số câu",
    "txt_words_per_sentence": "Số từ mỗi câu",
    "txt_avg_word_len": "Độ dài trung bình của từ",
    "txt_unique_ratio": "Tỷ lệ từ khác nhau",
    "txt_upper_ratio": "Tỷ lệ chữ cái viết hoa",
    "txt_allcaps_ratio": "Tỷ lệ từ VIẾT HOA TOÀN BỘ (từ 2 chữ cái)",
    "txt_digit_ratio": "Tỷ lệ chữ số",
    "txt_n_exclaim": "Số dấu chấm than",
    "txt_exclaim_per_sentence": "Số dấu chấm than mỗi câu",
    "txt_n_question": "Số dấu hỏi",
    "txt_negation_ratio": "Tỷ lệ từ phủ định",
    "txt_first_singular_ratio": "Tỷ lệ từ I, me, my...",
    "txt_first_plural_ratio": "Tỷ lệ từ we, us, our...",
    "txt_second_person_ratio": "Tỷ lệ từ you, your...",
}
_PERSON = {"txt_first_singular_ratio": {"i", "me", "my", "mine", "myself"},
           "txt_first_plural_ratio": {"we", "us", "our", "ours", "ourselves"},
           "txt_second_person_ratio": {"you", "your", "yours", "yourself", "yourselves"}}
_ALLCAPS = re.compile(r"\b[A-Z]{2,}\b")


def style_features(texts: list[str], texts_clean: list[str], chunk: int = 20_000) -> pd.DataFrame:
    parts = []
    for a in range(0, len(texts), chunk):
        # Yelp lưu dấu cách kép thành '\xa0 ': gộp khoảng trắng trước để không tính vào độ dài
        raw = [" ".join(str(t).split()) for t in texts[a:a + chunk]]
        clean = texts_clean[a:a + chunk]
        s = extract_surface_features(pd.DataFrame({"text_raw": raw, "text_clean": clean}))
        n, sent = s["text_word_count"].clip(lower=1), s["text_sentence_count"].clip(lower=1)
        d = pd.DataFrame({
            "txt_n_chars": s["text_char_len"], "txt_n_words": s["text_word_count"],
            "txt_n_sentences": s["text_sentence_count"], "txt_words_per_sentence": s["text_word_count"] / sent,
            "txt_avg_word_len": s["text_avg_word_len"], "txt_unique_ratio": s["text_unique_word_ratio"],
            "txt_upper_ratio": s["text_uppercase_ratio"],
            "txt_allcaps_ratio": np.array([len(_ALLCAPS.findall(t)) for t in raw]) / n,
            "txt_digit_ratio": s["text_digit_ratio"], "txt_n_exclaim": s["text_exclamation_count"],
            "txt_exclaim_per_sentence": s["text_exclamation_count"] / sent, "txt_n_question": s["text_question_count"],
            "txt_negation_ratio": s["text_negation_count"] / n})
        words = [t.split() for t in clean]
        for col, vocab in _PERSON.items():
            d[col] = np.array([sum(w in vocab for w in ws) for ws in words]) / n
        parts.append(d[list(STYLE)].astype(np.float32))
    return pd.concat(parts, ignore_index=True)


class TextFeatureExtractor:
    def __init__(self, n_terms: int = 0, svd_components: int = 100, vocab: int = 20_000, min_df: int = 5,
                 seed: int = 42):
        self.n_terms, self.svd_components, self.vocab, self.min_df, self.seed = (
            n_terms, svd_components, vocab, min_df, seed)

    def _tfidf(self, n: int) -> TfidfVectorizer:
        return TfidfVectorizer(ngram_range=(1, 2), min_df=self.min_df, max_df=0.95, max_features=n, sublinear_tf=True,
                               lowercase=False, token_pattern=r"(?u)\b\w+\b", dtype=np.float32)

    def fit(self, train: pd.DataFrame, texts_clean: list[str] | None = None) -> "TextFeatureExtractor":
        """Chỉ nhận review thuộc Train: có cột `split` mà lẫn tập khác thì báo lỗi."""
        if "split" in train.columns and not (train["split"] == "train").all():
            raise ValueError("TextFeatureExtractor.fit chỉ nhận review thuộc Train")
        clean = [clean_text(t) for t in train["text"]] if texts_clean is None else texts_clean
        self.terms_ = self._tfidf(self.n_terms).fit(clean) if self.n_terms else None
        self.tfidf_ = self.svd_ = None
        if self.svd_components:
            self.tfidf_ = self._tfidf(self.vocab)
            X = self.tfidf_.fit_transform(clean)
            self.svd_ = TruncatedSVD(min(self.svd_components, X.shape[1] - 1), random_state=self.seed).fit(X)
        return self

    def transform(self, reviews: pd.DataFrame, texts_clean: list[str] | None = None,
                  pairs: pd.DataFrame | None = None, chunk: int = 50_000) -> pd.DataFrame:
        clean = [clean_text(t) for t in reviews["text"]] if texts_clean is None else texts_clean
        parts = [near_duplicates.near_duplicate_features(reviews, clean, pairs),
                 style_features(reviews["text"].tolist(), clean)]
        if self.terms_ is not None:
            names = ["txt_w_" + t.replace(" ", "_") for t in self.terms_.get_feature_names_out()]
            parts.append(pd.DataFrame(self.terms_.transform(clean).toarray(), columns=names))
        if self.svd_ is not None:
            Z = [self.svd_.transform(self.tfidf_.transform(clean[a:a + chunk])) for a in range(0, len(clean), chunk)]
            names = [f"txt_svd_{k:03d}" for k in range(Z[0].shape[1])]
            parts.append(pd.DataFrame(np.vstack(Z).astype(np.float32), columns=names))
        return pd.concat(parts, axis=1)
