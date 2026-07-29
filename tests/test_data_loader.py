"""
test_data_loader.py
===================
Unit tests for src/data_loader.py

Covers:
  - get_missing_summary
  - align_dates_to_trading_days
  - load_stock_data (mocked yfinance)
  - MarketClosureError on empty yfinance response
  - Adj Close compatibility shim (_get_adj_close_col)
  - daily return calculation
"""

from __future__ import annotations

import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import (
    DataValidationError,
    MarketClosureError,
    _get_adj_close_col,
    align_dates_to_trading_days,
    get_missing_summary,
    load_stock_data,
    load_stock_from_csv,
)


# ── Tests: get_missing_summary ─────────────────────────────────────────────────

class TestGetMissingSummary:
    def test_no_missing(self, sample_news_df):
        result = get_missing_summary(sample_news_df)
        assert len(result) == 0, "Should find no missing values"

    def test_detects_missing(self):
        df = pd.DataFrame({"a": [1, None, 3], "b": [None, None, 3], "c": [1, 2, 3]})
        result = get_missing_summary(df)
        assert "a" in result.index
        assert "b" in result.index
        assert "c" not in result.index
        assert result.loc["b", "missing_count"] == 2

    def test_missing_pct_correct(self):
        df = pd.DataFrame({"x": [None, 1, None, 1]})
        result = get_missing_summary(df)
        assert result.loc["x", "missing_pct"] == 50.0

    def test_returns_dataframe(self, sample_news_df):
        result = get_missing_summary(sample_news_df)
        assert isinstance(result, pd.DataFrame)


# ── Tests: align_dates_to_trading_days ────────────────────────────────────────

class TestAlignDatesToTradingDays:
    def test_weekday_unchanged(self, sample_news_df):
        """Tuesday 2023-01-03 should stay as 2023-01-03."""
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

    def test_does_not_modify_original(self, sample_news_df):
        original_cols = set(sample_news_df.columns)
        _ = align_dates_to_trading_days(sample_news_df)
        assert set(sample_news_df.columns) == original_cols


# ── Tests: _get_adj_close_col shim ────────────────────────────────────────────

class TestGetAdjCloseCol:
    def test_returns_adj_close_when_present(self):
        df = pd.DataFrame({"Adj Close": [100.0], "Close": [101.0]})
        assert _get_adj_close_col(df) == "Adj Close"

    def test_falls_back_to_close(self):
        """yfinance >= 0.2.43 no longer emits 'Adj Close' separately."""
        df = pd.DataFrame({"Close": [100.0], "Open": [99.0]})
        assert _get_adj_close_col(df) == "Close"

    def test_raises_when_neither_present(self):
        df = pd.DataFrame({"Open": [99.0], "High": [101.0]})
        with pytest.raises(DataValidationError):
            _get_adj_close_col(df)


# ── Tests: load_stock_data (mocked yfinance) ───────────────────────────────────

class TestLoadStockData:
    def test_returns_dataframe_with_daily_return(self, mock_yfinance_download):
        df = load_stock_data("AAPL", start="2023-01-02", end="2023-02-01")
        assert isinstance(df, pd.DataFrame)
        assert "Daily_Return" in df.columns
        assert "Adj Close" in df.columns

    def test_ticker_irrelevant_when_mocked(self, mock_yfinance_download):
        """With mocked yfinance, any ticker should work."""
        df = load_stock_data("FAKE", start="2023-01-02", end="2023-02-01")
        assert not df.empty

    def test_raises_market_closure_error_on_empty(self, mock_yfinance_empty):
        """Empty yfinance response should raise MarketClosureError after retries."""
        with pytest.raises(MarketClosureError):
            load_stock_data("INVALID", start="2020-01-01", end="2020-01-02")

    def test_daily_return_first_row_is_nan(self, mock_yfinance_download):
        df = load_stock_data("AAPL", start="2023-01-02", end="2023-02-01")
        # After dropna(subset=["Adj Close"]), first Daily_Return should be NaN
        assert pd.isna(df["Daily_Return"].iloc[0])

    def test_daily_return_formula(self, mock_yfinance_download):
        df = load_stock_data("AAPL", start="2023-01-02", end="2023-02-01")
        expected = (
            (df["Adj Close"].iloc[1] - df["Adj Close"].iloc[0])
            / df["Adj Close"].iloc[0]
            * 100
        )
        assert abs(df["Daily_Return"].iloc[1] - expected) < 1e-8

    def test_save_csv(self, mock_yfinance_download, tmp_path):
        """Verify CSV is written when save_path is provided."""
        save_file = str(tmp_path / "stock_out.csv")
        load_stock_data("AAPL", start="2023-01-02", end="2023-02-01", save_path=save_file)
        assert os.path.exists(save_file)


# ── Tests: Daily Return standalone calculation ────────────────────────────────

class TestStockDailyReturn:
    def test_daily_return_calculation(self, sample_stock_df):
        df = sample_stock_df.copy()
        df["Daily_Return"] = df["Adj Close"].pct_change() * 100
        assert pd.isna(df["Daily_Return"].iloc[0])
        expected = (
            (df["Adj Close"].iloc[1] - df["Adj Close"].iloc[0])
            / df["Adj Close"].iloc[0]
            * 100
        )
        assert abs(df["Daily_Return"].iloc[1] - expected) < 1e-8

    def test_daily_return_length(self, sample_stock_df):
        df = sample_stock_df.copy()
        df["Daily_Return"] = df["Adj Close"].pct_change() * 100
        assert len(df["Daily_Return"]) == len(sample_stock_df)
