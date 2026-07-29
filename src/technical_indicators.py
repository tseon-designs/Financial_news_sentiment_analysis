"""
technical_indicators.py
=======================
Computes SMA, EMA, RSI, MACD using pandas-ta with manual fallbacks.

Hardened for production use:
  - Imports window defaults from src/config.py
  - RSI zero-division guard (flat price series → avg_loss = 0)
  - Full PEP 484 type annotations on all signatures
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_INDICATOR_PARAMS,
    RSI_OVERBOUGHT,
    RSI_OVERSOLD,
    TechnicalIndicatorParams,
)

logger = logging.getLogger(__name__)

try:
    import pandas_ta as ta

    _PANDAS_TA_AVAILABLE = True
except ImportError:
    _PANDAS_TA_AVAILABLE = False
    logger.warning("pandas-ta not found. Run: pip install pandas-ta")
    print("[WARN]  pandas-ta not found. Run: pip install pandas-ta")


def compute_sma(
    df: pd.DataFrame,
    windows: List[int] = DEFAULT_INDICATOR_PARAMS.sma_windows,
    price_col: str = DEFAULT_INDICATOR_PARAMS.price_col,
) -> pd.DataFrame:
    """
    Compute Simple Moving Averages for given window sizes.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV stock price DataFrame.
    windows : List[int]
        List of look-back periods in trading days.
    price_col : str
        Column to use as the price series.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with SMA_{window} columns appended.
    """
    df = df.copy()
    for w in windows:
        col = f"SMA_{w}"
        if _PANDAS_TA_AVAILABLE:
            df[col] = ta.sma(df[price_col], length=w)
        else:
            df[col] = df[price_col].rolling(window=w).mean()
    return df


def compute_ema(
    df: pd.DataFrame,
    windows: List[int] = DEFAULT_INDICATOR_PARAMS.ema_windows,
    price_col: str = DEFAULT_INDICATOR_PARAMS.price_col,
) -> pd.DataFrame:
    """
    Compute Exponential Moving Averages for given window sizes.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV stock price DataFrame.
    windows : List[int]
        List of look-back periods in trading days.
    price_col : str
        Column to use as the price series.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with EMA_{window} columns appended.
    """
    df = df.copy()
    for w in windows:
        col = f"EMA_{w}"
        if _PANDAS_TA_AVAILABLE:
            df[col] = ta.ema(df[price_col], length=w)
        else:
            df[col] = df[price_col].ewm(span=w, adjust=False).mean()
    return df


def compute_rsi(
    df: pd.DataFrame,
    window: int = DEFAULT_INDICATOR_PARAMS.rsi_window,
    price_col: str = DEFAULT_INDICATOR_PARAMS.price_col,
    overbought: float = RSI_OVERBOUGHT,
    oversold: float = RSI_OVERSOLD,
) -> pd.DataFrame:
    """
    Compute RSI with overbought / oversold boolean flag columns.

    Includes a zero-division guard: when the average loss over a window
    equals zero (flat or all-gaining price series), RSI is set to 100.0
    instead of raising ZeroDivisionError.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV stock price DataFrame.
    window : int
        RSI look-back period in trading days (default: 14).
    price_col : str
        Column to use as the price series.
    overbought : float
        RSI threshold above which the asset is considered overbought.
    oversold : float
        RSI threshold below which the asset is considered oversold.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with RSI_{window}, RSI_overbought, RSI_oversold columns.
    """
    df = df.copy()
    col = f"RSI_{window}"

    if _PANDAS_TA_AVAILABLE:
        df[col] = ta.rsi(df[price_col], length=window)
    else:
        delta = df[price_col].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=window).mean()
        avg_loss = loss.rolling(window=window).mean()

        # Zero-division guard: replace 0 avg_loss with NaN to avoid inf
        avg_loss = avg_loss.replace(0, np.nan)
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        # Where avg_loss was 0 (all gains), RSI = 100
        rsi = rsi.fillna(100.0)
        df[col] = rsi

    df["RSI_overbought"] = df[col] > overbought
    df["RSI_oversold"] = df[col] < oversold
    return df


def compute_macd(
    df: pd.DataFrame,
    fast: int = DEFAULT_INDICATOR_PARAMS.macd_fast,
    slow: int = DEFAULT_INDICATOR_PARAMS.macd_slow,
    signal: int = DEFAULT_INDICATOR_PARAMS.macd_signal,
    price_col: str = DEFAULT_INDICATOR_PARAMS.price_col,
) -> pd.DataFrame:
    """
    Compute MACD, Signal line, Histogram, and crossover boolean flags.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV stock price DataFrame.
    fast : int
        Fast EMA period (default: 12).
    slow : int
        Slow EMA period (default: 26).
    signal : int
        Signal EMA period (default: 9).
    price_col : str
        Column to use as the price series.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with MACD, MACD_Signal, MACD_Hist,
        MACD_Bullish, MACD_Bearish columns appended.
    """
    df = df.copy()
    if _PANDAS_TA_AVAILABLE:
        macd_df = ta.macd(df[price_col], fast=fast, slow=slow, signal=signal)
        if macd_df is not None and not macd_df.empty:
            df["MACD"] = macd_df.iloc[:, 0]
            df["MACD_Hist"] = macd_df.iloc[:, 1]
            df["MACD_Signal"] = macd_df.iloc[:, 2]
    else:
        ema_fast = df[price_col].ewm(span=fast, adjust=False).mean()
        ema_slow = df[price_col].ewm(span=slow, adjust=False).mean()
        df["MACD"] = ema_fast - ema_slow
        df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    df["MACD_Bullish"] = (df["MACD"] > df["MACD_Signal"]) & (
        df["MACD"].shift(1) <= df["MACD_Signal"].shift(1)
    )
    df["MACD_Bearish"] = (df["MACD"] < df["MACD_Signal"]) & (
        df["MACD"].shift(1) >= df["MACD_Signal"].shift(1)
    )
    return df


def compute_all_indicators(
    df: pd.DataFrame,
    params: TechnicalIndicatorParams = DEFAULT_INDICATOR_PARAMS,
) -> pd.DataFrame:
    """
    Run all technical indicators in a single call using config-driven defaults.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV stock price DataFrame.
    params : TechnicalIndicatorParams
        Dataclass holding all window parameters.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with SMA, EMA, RSI, and MACD columns added.
    """
    df = compute_sma(df, windows=params.sma_windows, price_col=params.price_col)
    df = compute_ema(df, windows=params.ema_windows, price_col=params.price_col)
    df = compute_rsi(df, window=params.rsi_window, price_col=params.price_col)
    df = compute_macd(
        df,
        fast=params.macd_fast,
        slow=params.macd_slow,
        signal=params.macd_signal,
        price_col=params.price_col,
    )
    print(
        f"[OK] Computed: SMA{params.sma_windows}, EMA{params.ema_windows}, "
        f"RSI({params.rsi_window}), MACD({params.macd_fast},{params.macd_slow},{params.macd_signal})"
    )
    return df
