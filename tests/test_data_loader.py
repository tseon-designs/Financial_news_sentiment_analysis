"""
test_data_loader.py
===================
Unit tests for src/data_loader.py
"""

import pytest
import pandas as pd
import numpy as np
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_loader import (
    get_missing_summary,
    align_dates_to_trading_days,
)


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_news_df():
    """Minimal news DataFrame for testing."""
    return pd.DataFrame({
        "headline": [
            "Apple beats earnings expectations",
            "Tesla stock tumbles after recall",
            "Amazon reports record revenue",
        ],
        "publisher": ["Reuters", "Bloomberg", "CNBC"],
        "date": pd.to_datetime([
            "2023-01-03 09:30:00",
            "2023-01-07 14:00:00",   # Saturday → should map to Monday 09
            "2023-01-08 08:00:00",   # Sunday → should map to Monday 09
        ]),
        "stock": ["AAPL", "TSLA", "AMZN"],
        "date_only": pd.to_datetime([
            "2023-01-03", "2023-01-07", "2023-01-08"
        ]),
    })


@pytest.fixture
def sample_stock_df():
    """Minimal stock price DataFrame for testing."""
    dates = pd.bdate_range("2023-01-01", periods=30)
    np.random.seed(42)
    prices = 150 + np.cumsum(np.random.randn(30))
    return pd.DataFrame({
        "Date": dates,
        "Open": prices * 0.99,
        "High": prices * 1.02,
        "Low": prices * 0.97,
        "Close": prices,
        "Adj Close": prices * 0.98,
        "Volume": np.random.randint(1_000_000, 10_000_000, 30),
    })


# ── Tests ───────────────────────────────────────────────────────────────────

class TestGetMissingSummary:
    def test_no_missing(self, sample_news_df):
        result = get_missing_summary(sample_news_df)
        assert len(result) == 0, "Should find no missing values"

    def test_detects_missing(self):
        df = pd.DataFrame({
            "a": [1, None, 3],
            "b": [None, None, 3],
            "c": [1, 2, 3],
        })
        result = get_missing_summary(df)
        assert "a" in result.index
        assert "b" in result.index
        assert "c" not in result.index
        assert result.loc["b", "missing_count"] == 2


class TestAlignDatesToTradingDays:
    def test_weekday_unchanged(self, sample_news_df):
        """Tuesday 2023-01-03 should remain unchanged."""
        aligned = align_dates_to_trading_days(sample_news_df)
        tuesday_row = aligned[aligned["date_only"] == pd.Timestamp("2023-01-03")]
        assert str(tuesday_row["trading_date"].values[0]) == "2023-01-03"

    def test_saturday_moves_to_monday(self, sample_news_df):
        """Saturday 2023-01-07 → Monday 2023-01-09."""
        aligned = align_dates_to_trading_days(sample_news_df)
        sat_row = aligned[aligned["date_only"] == pd.Timestamp("2023-01-07")]
        assert str(sat_row["trading_date"].values[0]) == "2023-01-09"

    def test_sunday_moves_to_monday(self, sample_news_df):
        """Sunday 2023-01-08 → Monday 2023-01-09."""
        aligned = align_dates_to_trading_days(sample_news_df)
        sun_row = aligned[aligned["date_only"] == pd.Timestamp("2023-01-08")]
        assert str(sun_row["trading_date"].values[0]) == "2023-01-09"

    def test_output_has_trading_date_column(self, sample_news_df):
        aligned = align_dates_to_trading_days(sample_news_df)
        assert "trading_date" in aligned.columns

    def test_row_count_preserved(self, sample_news_df):
        aligned = align_dates_to_trading_days(sample_news_df)
        assert len(aligned) == len(sample_news_df)


class TestStockDailyReturn:
    def test_daily_return_calculation(self, sample_stock_df):
        """Verify daily return formula: (close_t - close_t-1) / close_t-1 * 100"""
        df = sample_stock_df.copy()
        df["Daily_Return"] = df["Adj Close"].pct_change() * 100
        # First row should be NaN
        assert pd.isna(df["Daily_Return"].iloc[0])
        # Spot-check second row
        expected = (df["Adj Close"].iloc[1] - df["Adj Close"].iloc[0]) / df["Adj Close"].iloc[0] * 100
        assert abs(df["Daily_Return"].iloc[1] - expected) < 1e-8

    def test_daily_return_length(self, sample_stock_df):
        df = sample_stock_df.copy()
        df["Daily_Return"] = df["Adj Close"].pct_change() * 100
        assert len(df["Daily_Return"]) == len(sample_stock_df)
