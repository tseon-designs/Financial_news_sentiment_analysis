"""
conftest.py
===========
Shared pytest fixtures and mock helpers for the entire test suite.

Provides:
  - Mock yfinance responses (avoids real network calls in CI)
  - Synthetic news and stock DataFrames
  - Pre-merged sentiment + return DataFrames for correlation tests
"""

from __future__ import annotations

from datetime import date, datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest


# ── Stock Data Fixtures ────────────────────────────────────────────────────────

@pytest.fixture
def sample_stock_df() -> pd.DataFrame:
    """30-day synthetic OHLCV DataFrame (business days, seeded for reproducibility)."""
    np.random.seed(42)
    dates = pd.bdate_range("2023-01-02", periods=30)
    prices = 150 + np.cumsum(np.random.randn(30))
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": prices * 0.99,
            "High": prices * 1.02,
            "Low": prices * 0.97,
            "Close": prices,
            "Adj Close": prices * 0.98,
            "Volume": np.random.randint(1_000_000, 10_000_000, 30),
        }
    )


@pytest.fixture
def sample_stock_df_with_returns(sample_stock_df) -> pd.DataFrame:
    """sample_stock_df extended with a Daily_Return column."""
    df = sample_stock_df.copy()
    df["Daily_Return"] = df["Adj Close"].pct_change() * 100
    return df


# ── News / Sentiment Fixtures ──────────────────────────────────────────────────

@pytest.fixture
def sample_headlines_df() -> pd.DataFrame:
    """5-row headlines DataFrame with mixed sentiment."""
    return pd.DataFrame(
        {
            "headline": [
                "Apple crushes earnings, stock soars to record highs",
                "Tesla recall sends stock tumbling amid safety fears",
                "Markets flat ahead of Federal Reserve meeting",
                "Amazon announces partnership with major retailer",
                "Company faces regulatory probe over data practices",
            ],
            "stock": ["AAPL", "TSLA", "SPY", "AMZN", "GOOGL"],
            "trading_date": pd.to_datetime(
                ["2023-03-01", "2023-03-01", "2023-03-02", "2023-03-02", "2023-03-03"]
            ),
        }
    )


@pytest.fixture
def sample_news_df() -> pd.DataFrame:
    """Minimal news DataFrame matching load_news_data output schema."""
    return pd.DataFrame(
        {
            "headline": [
                "Apple beats earnings expectations",
                "Tesla stock tumbles after recall",
                "Amazon reports record revenue",
            ],
            "publisher": ["Reuters", "Bloomberg", "CNBC"],
            "date": pd.to_datetime(
                ["2023-01-03 09:30:00", "2023-01-07 14:00:00", "2023-01-08 08:00:00"]
            ),
            "stock": ["AAPL", "TSLA", "AMZN"],
            "date_only": pd.to_datetime(["2023-01-03", "2023-01-07", "2023-01-08"]),
        }
    )


# ── Merged / Correlation Fixtures ──────────────────────────────────────────────

@pytest.fixture
def sample_merged_df() -> pd.DataFrame:
    """
    Pre-merged sentiment + return DataFrame for correlation tests.
    Contains 30 synthetic rows spanning Jan 2023.
    """
    np.random.seed(99)
    dates = pd.bdate_range("2023-01-02", periods=30)
    sentiment = np.random.uniform(-0.5, 0.5, 30)
    # Introduce weak positive correlation with returns
    returns = sentiment * 1.5 + np.random.normal(0, 1.0, 30)

    return pd.DataFrame(
        {
            "trading_date": dates,
            "avg_sentiment": sentiment,
            "Daily_Return": returns,
            "sentiment_label": [
                "Positive" if s > 0.05 else "Negative" if s < -0.05 else "Neutral"
                for s in sentiment
            ],
        }
    )


# ── yfinance Mock Fixture ──────────────────────────────────────────────────────

@pytest.fixture
def mock_yfinance_download(sample_stock_df):
    """
    Pytest fixture that patches yfinance.download to return sample_stock_df.

    Usage in test:
        def test_something(mock_yfinance_download):
            df = load_stock_data("AAPL")
            assert not df.empty
    """
    with patch("yfinance.download", return_value=sample_stock_df) as mock_dl:
        yield mock_dl


@pytest.fixture
def mock_yfinance_empty():
    """
    Pytest fixture that patches yfinance.download to return an empty DataFrame,
    simulating a market closure / bad ticker / rate-limit response.
    """
    empty_df = pd.DataFrame()
    with patch("yfinance.download", return_value=empty_df) as mock_dl:
        yield mock_dl
