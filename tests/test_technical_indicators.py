"""
test_technical_indicators.py
============================
Unit tests for src/technical_indicators.py

Covers:
  - SMA, EMA, RSI, MACD (existing coverage preserved)
  - RSI boundary: all-gains series → RSI = 100
  - RSI boundary: all-losses series → RSI = 0
  - RSI zero-division guard: flat (constant) price series
  - compute_all_indicators with config-driven TechnicalIndicatorParams
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import TechnicalIndicatorParams
from src.technical_indicators import (
    compute_all_indicators,
    compute_ema,
    compute_macd,
    compute_rsi,
    compute_sma,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def stock_df():
    """60 days of synthetic OHLCV data — enough for all indicators."""
    np.random.seed(99)
    n = 60
    dates = pd.bdate_range("2023-01-01", periods=n)
    prices = 200 + np.cumsum(np.random.randn(n) * 2)
    prices = np.abs(prices)
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": prices * 0.99,
            "High": prices * 1.02,
            "Low": prices * 0.97,
            "Close": prices,
            "Adj Close": prices * 0.98,
            "Volume": np.random.randint(5_000_000, 50_000_000, n),
        }
    )


@pytest.fixture
def all_gains_df():
    """Strictly increasing price series — RSI manual calc should approach 100."""
    n = 30
    prices = np.arange(100.0, 100.0 + n)  # monotonically increasing
    return pd.DataFrame({"Close": prices, "Date": pd.bdate_range("2023-01-01", periods=n)})


@pytest.fixture
def all_losses_df():
    """Strictly decreasing price series — RSI manual calc should approach 0."""
    n = 30
    prices = np.arange(130.0, 130.0 - n, -1.0)  # monotonically decreasing
    return pd.DataFrame({"Close": prices, "Date": pd.bdate_range("2023-01-01", periods=n)})


@pytest.fixture
def flat_price_df():
    """Constant price series — avg_loss = 0, RSI zero-division guard required."""
    n = 30
    prices = np.full(n, 150.0)
    return pd.DataFrame({"Close": prices, "Date": pd.bdate_range("2023-01-01", periods=n)})


# ── SMA Tests ─────────────────────────────────────────────────────────────────

class TestComputeSMA:
    def test_adds_sma_columns(self, stock_df):
        result = compute_sma(stock_df, windows=[20, 50])
        assert "SMA_20" in result.columns
        assert "SMA_50" in result.columns

    def test_does_not_modify_original(self, stock_df):
        original_cols = set(stock_df.columns)
        compute_sma(stock_df, windows=[20])
        assert set(stock_df.columns) == original_cols

    def test_sma_nan_at_start(self, stock_df):
        result = compute_sma(stock_df, windows=[20])
        assert result["SMA_20"].iloc[:19].isna().all()

    def test_sma_values_after_window(self, stock_df):
        result = compute_sma(stock_df, windows=[5])
        expected = stock_df["Close"].iloc[1:6].mean()
        assert abs(result["SMA_5"].iloc[5] - expected) < 1e-6

    def test_preserves_row_count(self, stock_df):
        result = compute_sma(stock_df, windows=[20])
        assert len(result) == len(stock_df)

    def test_single_window(self, stock_df):
        result = compute_sma(stock_df, windows=[10])
        assert "SMA_10" in result.columns

    def test_multiple_windows(self, stock_df):
        result = compute_sma(stock_df, windows=[5, 10, 20])
        for w in [5, 10, 20]:
            assert f"SMA_{w}" in result.columns


# ── EMA Tests ─────────────────────────────────────────────────────────────────

class TestComputeEMA:
    def test_adds_ema_columns(self, stock_df):
        result = compute_ema(stock_df, windows=[12, 26])
        assert "EMA_12" in result.columns
        assert "EMA_26" in result.columns

    def test_preserves_row_count(self, stock_df):
        result = compute_ema(stock_df, windows=[12])
        assert len(result) == len(stock_df)

    def test_ema_not_all_nan(self, stock_df):
        result = compute_ema(stock_df, windows=[12])
        assert result["EMA_12"].notna().any()

    def test_does_not_modify_original(self, stock_df):
        original_cols = set(stock_df.columns)
        compute_ema(stock_df, windows=[12])
        assert set(stock_df.columns) == original_cols


# ── RSI Tests ─────────────────────────────────────────────────────────────────

class TestComputeRSI:
    def test_adds_rsi_column(self, stock_df):
        result = compute_rsi(stock_df, window=14)
        assert "RSI_14" in result.columns

    def test_rsi_range(self, stock_df):
        result = compute_rsi(stock_df, window=14)
        valid = result["RSI_14"].dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_adds_signal_columns(self, stock_df):
        result = compute_rsi(stock_df, window=14)
        assert "RSI_overbought" in result.columns
        assert "RSI_oversold" in result.columns

    def test_overbought_above_70(self, stock_df):
        result = compute_rsi(stock_df, window=14)
        overbought = result[result["RSI_overbought"]]
        if len(overbought) > 0:
            assert (overbought["RSI_14"] > 70).all()

    def test_oversold_below_30(self, stock_df):
        result = compute_rsi(stock_df, window=14)
        oversold = result[result["RSI_oversold"]]
        if len(oversold) > 0:
            assert (oversold["RSI_14"] < 30).all()

    def test_preserves_row_count(self, stock_df):
        result = compute_rsi(stock_df, window=14)
        assert len(result) == len(stock_df)

    # ── Boundary tests (new) ──
    def test_flat_price_no_zero_division(self, flat_price_df):
        """
        Constant price → all gains = 0 AND all losses = 0.
        The zero-division guard must prevent inf/NaN and return 100 or NaN.
        """
        result = compute_rsi(flat_price_df, window=5)
        valid = result["RSI_5"].dropna()
        # All valid values should be 100 (no loss → RSI max) or guard returned NaN
        assert (valid == 100.0).all() or valid.empty

    def test_all_gains_rsi_high(self, all_gains_df):
        """Monotonically increasing prices → RSI should be >= 90 after warmup."""
        result = compute_rsi(all_gains_df, window=5)
        valid = result["RSI_5"].dropna()
        assert (valid >= 90.0).all(), (
            f"Expected RSI >= 90 for all-gains series, got: {valid.tolist()}"
        )

    def test_all_losses_rsi_low(self, all_losses_df):
        """Monotonically decreasing prices → RSI should be <= 10 after warmup."""
        result = compute_rsi(all_losses_df, window=5)
        valid = result["RSI_5"].dropna()
        assert (valid <= 10.0).all(), (
            f"Expected RSI <= 10 for all-losses series, got: {valid.tolist()}"
        )


# ── MACD Tests ────────────────────────────────────────────────────────────────

class TestComputeMACD:
    def test_adds_macd_columns(self, stock_df):
        result = compute_macd(stock_df)
        assert "MACD" in result.columns
        assert "MACD_Signal" in result.columns
        assert "MACD_Hist" in result.columns

    def test_adds_crossover_columns(self, stock_df):
        result = compute_macd(stock_df)
        assert "MACD_Bullish" in result.columns
        assert "MACD_Bearish" in result.columns

    def test_histogram_equals_macd_minus_signal(self, stock_df):
        result = compute_macd(stock_df)
        clean = result.dropna(subset=["MACD", "MACD_Signal", "MACD_Hist"])
        diff = (clean["MACD"] - clean["MACD_Signal"] - clean["MACD_Hist"]).abs()
        assert (diff < 1e-6).all()

    def test_preserves_row_count(self, stock_df):
        result = compute_macd(stock_df)
        assert len(result) == len(stock_df)

    def test_bullish_bearish_not_both_true(self, stock_df):
        result = compute_macd(stock_df)
        both_true = result["MACD_Bullish"] & result["MACD_Bearish"]
        assert not both_true.any()


# ── All Indicators + Config-Driven Params ─────────────────────────────────────

class TestComputeAllIndicators:
    def test_all_expected_columns_present(self, stock_df):
        result = compute_all_indicators(stock_df)
        expected = ["SMA_20", "SMA_50", "EMA_12", "EMA_26",
                    "RSI_14", "MACD", "MACD_Signal", "MACD_Hist"]
        for col in expected:
            assert col in result.columns, f"Missing column: {col}"

    def test_preserves_row_count(self, stock_df):
        result = compute_all_indicators(stock_df)
        assert len(result) == len(stock_df)

    def test_custom_params_respected(self, stock_df):
        """Custom TechnicalIndicatorParams should override defaults."""
        custom = TechnicalIndicatorParams(
            sma_windows=[10],
            ema_windows=[5],
            rsi_window=7,
        )
        result = compute_all_indicators(stock_df, params=custom)
        assert "SMA_10" in result.columns
        assert "EMA_5" in result.columns
        assert "RSI_7" in result.columns
        # Default windows should NOT appear
        assert "SMA_20" not in result.columns
        assert "EMA_12" not in result.columns
