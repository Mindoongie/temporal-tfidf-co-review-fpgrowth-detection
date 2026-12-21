"""Test cho phần làm sạch và đọc văn bản của P2 (src/text/preprocess.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.text.preprocess import (
    PreprocessConfig,
    build_dual_text_corpus,
    clean_text,
    load_reviews,
    parse_utc_timestamp,
)


def test_parse_utc_timestamp_and_reject_ambiguous() -> None:
    ts_date = parse_utc_timestamp("2024-01-01")
    ts_offset = parse_utc_timestamp("2024-01-02T07:00:00+07:00")
    assert ts_date == pd.Timestamp("2024-01-01T00:00:00Z")
    assert ts_offset == pd.Timestamp("2024-01-02T00:00:00Z")

    for bad in ("2024-01-02T07:00:00", "2024/01/02", "2024-02-30", 1704067200):
        with pytest.raises(ValueError):
            parse_utc_timestamp(bad)


def test_schema_validation_rejects_duplicate_or_missing(tmp_path: Path) -> None:
    dup_file = tmp_path / "dup.jsonl"
    dup_file.write_text(
        "\n".join(
            [
                '{"review_id":"r1","user_id":"u1","product_id":"p1","timestamp":"2024-01-01","text":"hi"}',
                '{"review_id":"r1","user_id":"u2","product_id":"p1","timestamp":"2024-01-02","text":"hello"}',
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate review_id"):
        load_reviews(dup_file)

    missing_col = tmp_path / "missing.jsonl"
    missing_col.write_text(
        '{"review_id":"r1","user_id":"u1","product_id":"p1","timestamp":"2024-01-01"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing required columns"):
        load_reviews(missing_col)


def test_clean_text_preserves_negations_and_dual_corpus() -> None:
    raw = "<p>I didn't like it, isn't good &amp; won't buy again! http://spam.test</p>"
    cleaned = clean_text(raw, PreprocessConfig())
    assert "did not" in cleaned
    assert "is not" in cleaned
    assert "will not" in cleaned
    assert "http" not in cleaned
    assert "<p>" not in cleaned

    df = pd.DataFrame(
        {
            "review_id": ["r1", "r2", "r3"],
            "user_id": ["u1", "u2", "u3"],
            "product_id": ["p1", "p1", "p1"],
            "decision_time": ["2024-01-01T00:00:00Z"] * 3,
            "snapshot_cutoff": ["2024-01-10T00:00:00Z"] * 3,
            "split": ["train", "train", "train"],
            "text_raw": [
                "Not good at all",
                "Never buy this again",
                "No problem with delivery",
            ],
        }
    )
    corpus = build_dual_text_corpus(df)
    assert corpus["text_raw"].tolist()[0] == "Not good at all"
    assert corpus["text_has_negation"].tolist() == [1, 1, 1]
