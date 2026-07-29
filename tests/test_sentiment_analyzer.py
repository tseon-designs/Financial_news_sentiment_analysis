"""
test_sentiment_analyzer.py
==========================
Unit tests for src/sentiment_analyzer.py

Covers:
  - classify_sentiment (including NaN, None, custom thresholds)
  - get_vader_scores (including empty string, NaN, numeric, emoji)
  - score_headlines_vader (including edge-case headline types)
  - aggregate_daily_sentiment
  - sentiment_summary_stats (percentages sum to 100)
  - SentimentThresholds validation from config
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import SentimentThresholds
from src.sentiment_analyzer import (
    aggregate_daily_sentiment,
    classify_sentiment,
    get_vader_scores,
    score_headlines_vader,
    sentiment_summary_stats,
)


# ── Tests: SentimentThresholds config validation ──────────────────────────────

class TestSentimentThresholdsConfig:
    def test_default_thresholds_valid(self):
        t = SentimentThresholds()
        assert t.pos_threshold == 0.05
        assert t.neg_threshold == -0.05

    def test_custom_thresholds(self):
        t = SentimentThresholds(pos_threshold=0.15, neg_threshold=-0.10)
        assert t.pos_threshold == 0.15
        assert t.neg_threshold == -0.10

    def test_invalid_thresholds_raise(self):
        with pytest.raises(ValueError):
            SentimentThresholds(pos_threshold=-0.10, neg_threshold=0.05)


# ── Tests: classify_sentiment ─────────────────────────────────────────────────

class TestClassifySentiment:
    def test_positive_score(self):
        assert classify_sentiment(0.5) == "Positive"

    def test_negative_score(self):
        assert classify_sentiment(-0.3) == "Negative"

    def test_neutral_score(self):
        assert classify_sentiment(0.01) == "Neutral"

    def test_exactly_at_positive_threshold(self):
        assert classify_sentiment(0.05) == "Positive"

    def test_exactly_at_negative_threshold(self):
        assert classify_sentiment(-0.05) == "Negative"

    def test_just_inside_neutral(self):
        assert classify_sentiment(0.04) == "Neutral"
        assert classify_sentiment(-0.04) == "Neutral"

    def test_custom_thresholds_via_kwargs(self):
        assert classify_sentiment(0.2, pos_thresh=0.3) == "Neutral"
        assert classify_sentiment(0.4, pos_thresh=0.3) == "Positive"

    def test_custom_thresholds_via_object(self):
        t = SentimentThresholds(pos_threshold=0.20, neg_threshold=-0.20)
        assert classify_sentiment(0.15, thresholds=t) == "Neutral"
        assert classify_sentiment(0.25, thresholds=t) == "Positive"
        assert classify_sentiment(-0.25, thresholds=t) == "Negative"

    # ── Edge cases ──
    def test_nan_returns_neutral(self):
        assert classify_sentiment(float("nan")) == "Neutral"

    def test_none_returns_neutral(self):
        assert classify_sentiment(None) == "Neutral"

    def test_max_positive(self):
        assert classify_sentiment(1.0) == "Positive"

    def test_max_negative(self):
        assert classify_sentiment(-1.0) == "Negative"


# ── Tests: get_vader_scores ───────────────────────────────────────────────────

class TestGetVaderScores:
    def test_returns_dict_with_required_keys(self):
        result = get_vader_scores("Stock market soars to all-time high")
        assert isinstance(result, dict)
        for key in ["neg", "neu", "pos", "compound"]:
            assert key in result

    def test_compound_range(self):
        result = get_vader_scores("Great earnings beat!")
        assert -1.0 <= result["compound"] <= 1.0

    def test_positive_headline(self):
        result = get_vader_scores("Amazing record profits, investors celebrate")
        assert result["compound"] > 0

    def test_negative_headline(self):
        result = get_vader_scores("Stock crashes amid massive losses and scandal")
        assert result["compound"] < 0

    def test_handles_empty_string(self):
        result = get_vader_scores("")
        assert isinstance(result, dict)
        assert result["compound"] == 0.0

    def test_handles_nan_input(self):
        """NaN should be coerced to empty string, not raise."""
        result = get_vader_scores(float("nan"))
        assert isinstance(result, dict)

    def test_handles_none_input(self):
        result = get_vader_scores(None)
        assert isinstance(result, dict)

    def test_handles_numeric_input(self):
        """Pure numeric string (e.g. a ticker price) should not crash."""
        result = get_vader_scores(12345)
        assert isinstance(result, dict)

    def test_handles_whitespace_only(self):
        result = get_vader_scores("     ")
        assert isinstance(result, dict)


# ── Tests: score_headlines_vader ──────────────────────────────────────────────

class TestScoreHeadlinesVader:
    def test_adds_sentiment_columns(self, sample_headlines_df):
        result = score_headlines_vader(sample_headlines_df)
        for col in ["sentiment_compound", "sentiment_pos", "sentiment_neg",
                    "sentiment_neu", "sentiment_label"]:
            assert col in result.columns

    def test_preserves_row_count(self, sample_headlines_df):
        result = score_headlines_vader(sample_headlines_df)
        assert len(result) == len(sample_headlines_df)

    def test_compound_in_range(self, sample_headlines_df):
        result = score_headlines_vader(sample_headlines_df)
        assert result["sentiment_compound"].between(-1, 1).all()

    def test_label_values_valid(self, sample_headlines_df):
        result = score_headlines_vader(sample_headlines_df)
        valid_labels = {"Positive", "Negative", "Neutral"}
        assert set(result["sentiment_label"].unique()).issubset(valid_labels)

    def test_does_not_modify_original(self, sample_headlines_df):
        original_cols = set(sample_headlines_df.columns)
        _ = score_headlines_vader(sample_headlines_df)
        assert set(sample_headlines_df.columns) == original_cols

    def test_handles_nan_headline(self, sample_headlines_df):
        """NaN headlines should be scored as neutral (not crash)."""
        df = sample_headlines_df.copy()
        df.loc[0, "headline"] = float("nan")
        result = score_headlines_vader(df)
        assert len(result) == len(df)

    def test_handles_none_headline(self, sample_headlines_df):
        df = sample_headlines_df.copy()
        df.loc[0, "headline"] = None
        result = score_headlines_vader(df)
        assert len(result) == len(df)

    def test_raises_on_missing_column(self, sample_headlines_df):
        with pytest.raises(KeyError):
            score_headlines_vader(sample_headlines_df, text_col="nonexistent_col")

    def test_custom_thresholds_applied(self, sample_headlines_df):
        strict = SentimentThresholds(pos_threshold=0.9, neg_threshold=-0.9)
        result = score_headlines_vader(sample_headlines_df, thresholds=strict)
        # With extreme thresholds, most headlines should be Neutral
        assert (result["sentiment_label"] == "Neutral").sum() >= 3


# ── Tests: aggregate_daily_sentiment ─────────────────────────────────────────

class TestAggregateDailySentiment:
    def test_aggregation_reduces_rows(self, sample_headlines_df):
        scored = score_headlines_vader(sample_headlines_df)
        agg = aggregate_daily_sentiment(scored)
        assert len(agg) <= len(scored)

    def test_has_required_columns(self, sample_headlines_df):
        scored = score_headlines_vader(sample_headlines_df)
        agg = aggregate_daily_sentiment(scored)
        for col in ["avg_sentiment", "article_count", "sentiment_label"]:
            assert col in agg.columns

    def test_article_count_positive(self, sample_headlines_df):
        scored = score_headlines_vader(sample_headlines_df)
        agg = aggregate_daily_sentiment(scored)
        assert (agg["article_count"] > 0).all()

    def test_avg_sentiment_in_range(self, sample_headlines_df):
        scored = score_headlines_vader(sample_headlines_df)
        agg = aggregate_daily_sentiment(scored)
        assert agg["avg_sentiment"].between(-1, 1).all()


# ── Tests: sentiment_summary_stats ───────────────────────────────────────────

class TestSentimentSummaryStats:
    def test_returns_dict(self, sample_headlines_df):
        scored = score_headlines_vader(sample_headlines_df)
        stats = sentiment_summary_stats(scored)
        assert isinstance(stats, dict)

    def test_percentages_sum_to_100(self, sample_headlines_df):
        scored = score_headlines_vader(sample_headlines_df)
        stats = sentiment_summary_stats(scored)
        total = stats["positive_pct"] + stats["negative_pct"] + stats["neutral_pct"]
        assert abs(total - 100.0) < 0.01

    def test_has_expected_keys(self, sample_headlines_df):
        scored = score_headlines_vader(sample_headlines_df)
        stats = sentiment_summary_stats(scored)
        for key in ["mean", "median", "std", "min", "max",
                    "positive_pct", "negative_pct", "neutral_pct"]:
            assert key in stats

    def test_mean_within_range(self, sample_headlines_df):
        scored = score_headlines_vader(sample_headlines_df)
        stats = sentiment_summary_stats(scored)
        assert -1.0 <= stats["mean"] <= 1.0
