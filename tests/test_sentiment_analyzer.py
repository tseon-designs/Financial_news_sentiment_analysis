"""
test_sentiment_analyzer.py
==========================
Unit tests for src/sentiment_analyzer.py
"""

import pytest
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.sentiment_analyzer import (
    classify_sentiment,
    get_vader_scores,
    score_headlines_vader,
    aggregate_daily_sentiment,
    sentiment_summary_stats,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_headlines_df():
    return pd.DataFrame({
        "headline": [
            "Apple crushes earnings, stock soars to record highs",
            "Tesla recall sends stock tumbling amid safety fears",
            "Markets flat ahead of Federal Reserve meeting",
            "Amazon announces partnership with major retailer",
            "Company faces regulatory probe over data practices",
        ],
        "stock": ["AAPL", "TSLA", "SPY", "AMZN", "GOOGL"],
        "trading_date": pd.to_datetime([
            "2023-03-01", "2023-03-01", "2023-03-02",
            "2023-03-02", "2023-03-03"
        ]),
    })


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

    def test_custom_thresholds(self):
        assert classify_sentiment(0.2, pos_thresh=0.3) == "Neutral"
        assert classify_sentiment(0.4, pos_thresh=0.3) == "Positive"


# ── Tests: get_vader_scores ──────────────────────────────────────────────────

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

    def test_neutral_headline(self):
        result = get_vader_scores("Company files quarterly report with regulators")
        # Neutral compound is near zero; just check it's valid
        assert -1.0 <= result["compound"] <= 1.0

    def test_handles_empty_string(self):
        result = get_vader_scores("")
        assert isinstance(result, dict)


# ── Tests: score_headlines_vader ─────────────────────────────────────────────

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
