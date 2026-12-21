"""P2: văn bản (làm sạch, phong cách, TF-IDF + SVD, review gần trùng)."""
from .near_duplicates import near_duplicate_features, near_duplicate_pairs
from .preprocess import PreprocessConfig, clean_text
from .text_features import TextFeatureExtractor, style_features

__all__ = [
    "PreprocessConfig",
    "TextFeatureExtractor",
    "clean_text",
    "near_duplicate_features",
    "near_duplicate_pairs",
    "style_features",
]
