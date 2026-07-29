"""
test_correlation_analysis.py
============================
Unit tests for src/correlation_analysis.py

Covers:
  - merge_sentiment_returns: inner join, mismatched dates, empty result
  - pearson_correlation: perfect correlation, anticorrelation, single-row guard
  - plot functions: smoke-tests with Agg backend (no display)
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.correlation_analysis import (
    merge_sentiment_returns,
    pearson_correlation,
    plot_avg_return_by_sentiment_category,
    plot_scatter_correlation,
    plot_sentiment_vs_price_timeline,
)


# ── Tests: merge_sentiment_returns ────────────────────────────────────────────

class TestMergeSentimentReturns:
    def test_returns_matched_rows(self, sample_merged_df, sample_stock_df_with_returns):
        """Inner join on overlapping dates should return non-empty DataFrame."""
        # Build a sentiment_df from the merged fixture
        sentiment_df = sample_merged_df[["trading_date", "avg_sentiment"]].copy()
        stock_df = sample_stock_df_with_returns.rename(columns={"Date": "Date"})

        # Align dates so at least some overlap
        sentiment_df["trading_date"] = sample_stock_df_with_returns["Date"].values

        merged = merge_sentiment_returns(sentiment_df, stock_df)
        assert isinstance(merged, pd.DataFrame)
        assert not merged.empty

    def test_mismatched_dates_returns_empty(self):
        """Non-overlapping date ranges should return an empty DataFrame, not raise."""
        sentiment_df = pd.DataFrame(
            {
                "trading_date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
                "avg_sentiment": [0.1, -0.1],
                "stock": ["AAPL", "AAPL"],
            }
        )
        stock_df = pd.DataFrame(
            {
                "Date": pd.to_datetime(["2023-06-01", "2023-06-02"]),
                "Daily_Return": [0.5, -0.3],
            }
        )
        merged = merge_sentiment_returns(sentiment_df, stock_df)
        assert isinstance(merged, pd.DataFrame)
        assert merged.empty

    def test_drops_nan_sentiment(self, sample_merged_df, sample_stock_df_with_returns):
        """Rows with NaN sentiment should be dropped from the merged result."""
        sentiment_df = sample_merged_df[["trading_date", "avg_sentiment"]].copy()
        sentiment_df.loc[0, "avg_sentiment"] = float("nan")
        sentiment_df["trading_date"] = sample_stock_df_with_returns["Date"].values
        stock_df = sample_stock_df_with_returns

        merged = merge_sentiment_returns(sentiment_df, stock_df)
        assert merged["avg_sentiment"].notna().all()

    def test_output_has_both_columns(self, sample_merged_df, sample_stock_df_with_returns):
        sentiment_df = sample_merged_df[["trading_date", "avg_sentiment"]].copy()
        sentiment_df["trading_date"] = sample_stock_df_with_returns["Date"].values
        merged = merge_sentiment_returns(sentiment_df, sample_stock_df_with_returns)
        assert "avg_sentiment" in merged.columns
        assert "Daily_Return" in merged.columns


# ── Tests: pearson_correlation ────────────────────────────────────────────────

class TestPearsonCorrelation:
    def test_perfect_positive_correlation(self):
        """Perfectly correlated data → r ≈ 1.0."""
        x = np.linspace(-1, 1, 50)
        df = pd.DataFrame({"avg_sentiment": x, "Daily_Return": x * 2})
        result = pearson_correlation(df)
        assert abs(result["corr"] - 1.0) < 1e-6

    def test_perfect_negative_correlation(self):
        """Perfectly anti-correlated data → r ≈ -1.0."""
        x = np.linspace(-1, 1, 50)
        df = pd.DataFrame({"avg_sentiment": x, "Daily_Return": -x * 2})
        result = pearson_correlation(df)
        assert abs(result["corr"] + 1.0) < 1e-6

    def test_returns_expected_keys(self, sample_merged_df):
        result = pearson_correlation(sample_merged_df)
        for key in ["corr", "p_value", "n", "strength", "direction",
                    "significant", "interpretation"]:
            assert key in result

    def test_n_matches_clean_rows(self, sample_merged_df):
        clean = sample_merged_df[["avg_sentiment", "Daily_Return"]].dropna()
        result = pearson_correlation(sample_merged_df)
        assert result["n"] == len(clean)

    def test_significant_flag_consistent(self, sample_merged_df):
        result = pearson_correlation(sample_merged_df)
        assert result["significant"] == (result["p_value"] < 0.05)

    def test_raises_on_single_row(self):
        df = pd.DataFrame({"avg_sentiment": [0.1], "Daily_Return": [0.5]})
        with pytest.raises(ValueError, match="at least 2"):
            pearson_correlation(df)

    def test_raises_on_all_nan(self):
        df = pd.DataFrame(
            {"avg_sentiment": [np.nan, np.nan], "Daily_Return": [np.nan, np.nan]}
        )
        with pytest.raises(ValueError, match="at least 2"):
            pearson_correlation(df)

    def test_strength_labels(self):
        """Verify strength labels map correctly to correlation magnitude."""
        def _corr_df(r):
            x = np.linspace(0, 1, 100)
            noise = np.random.default_rng(0).normal(0, np.sqrt(1 - r**2), 100)
            return pd.DataFrame({"avg_sentiment": x, "Daily_Return": r * x + noise})

        result_strong = pearson_correlation(_corr_df(0.8))
        assert result_strong["strength"] in {"strong", "moderate"}

        result_neg = pearson_correlation(_corr_df(-0.8))
        assert result_neg["direction"] == "negative"


# ── Tests: Plot functions (smoke tests) ───────────────────────────────────────

class TestCorrelationPlots:
    def test_scatter_plot_runs(self, sample_merged_df, tmp_path):
        import matplotlib
        matplotlib.use("Agg")

        save_path = str(tmp_path / "scatter.png")
        plot_scatter_correlation(sample_merged_df, save_path=save_path)
        assert os.path.exists(save_path)

    def test_avg_return_bar_runs(self, sample_merged_df, tmp_path):
        import matplotlib
        matplotlib.use("Agg")

        save_path = str(tmp_path / "bar.png")
        plot_avg_return_by_sentiment_category(sample_merged_df, save_path=save_path)
        assert os.path.exists(save_path)

    def test_timeline_plot_runs(self, sample_merged_df, tmp_path):
        import matplotlib
        matplotlib.use("Agg")

        save_path = str(tmp_path / "timeline.png")
        plot_sentiment_vs_price_timeline(sample_merged_df, save_path=save_path)
        assert os.path.exists(save_path)

    def test_scatter_with_corr_result(self, sample_merged_df, tmp_path):
        import matplotlib
        matplotlib.use("Agg")

        corr = pearson_correlation(sample_merged_df)
        save_path = str(tmp_path / "scatter_corr.png")
        plot_scatter_correlation(
            sample_merged_df, corr_result=corr, ticker="AAPL", save_path=save_path
        )
        assert os.path.exists(save_path)
