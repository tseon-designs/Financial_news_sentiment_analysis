"""
technical_indicators.py
=======================
Computes SMA, EMA, RSI, MACD using pandas-ta with manual fallbacks.
"""

import pandas as pd
import numpy as np

try:
    import pandas_ta as ta
    _PANDAS_TA_AVAILABLE = True
except ImportError:
    _PANDAS_TA_AVAILABLE = False
    print("⚠️  pandas-ta not found. Run: pip install pandas-ta")


def compute_sma(df: pd.DataFrame, windows: list = [20, 50], price_col: str = "Close") -> pd.DataFrame:
    """Compute Simple Moving Averages for given window sizes."""
    df = df.copy()
    for w in windows:
        col = f"SMA_{w}"
        if _PANDAS_TA_AVAILABLE:
            df[col] = ta.sma(df[price_col], length=w)
        else:
            df[col] = df[price_col].rolling(window=w).mean()
    return df


def compute_ema(df: pd.DataFrame, windows: list = [12, 26], price_col: str = "Close") -> pd.DataFrame:
    """Compute Exponential Moving Averages for given window sizes."""
    df = df.copy()
    for w in windows:
        col = f"EMA_{w}"
        if _PANDAS_TA_AVAILABLE:
            df[col] = ta.ema(df[price_col], length=w)
        else:
            df[col] = df[price_col].ewm(span=w, adjust=False).mean()
    return df


def compute_rsi(df: pd.DataFrame, window: int = 14, price_col: str = "Close") -> pd.DataFrame:
    """
    Compute RSI. RSI > 70 = Overbought, RSI < 30 = Oversold.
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
        rs = avg_gain / avg_loss
        df[col] = 100 - (100 / (1 + rs))
    df["RSI_overbought"] = df[col] > 70
    df["RSI_oversold"] = df[col] < 30
    return df


def compute_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26,
                 signal: int = 9, price_col: str = "Close") -> pd.DataFrame:
    """Compute MACD, Signal line, and Histogram. Detect crossovers."""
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
    df["MACD_Bullish"] = (df["MACD"] > df["MACD_Signal"]) & (df["MACD"].shift(1) <= df["MACD_Signal"].shift(1))
    df["MACD_Bearish"] = (df["MACD"] < df["MACD_Signal"]) & (df["MACD"].shift(1) >= df["MACD_Signal"].shift(1))
    return df


def compute_all_indicators(df: pd.DataFrame, price_col: str = "Close",
                           sma_windows: list = [20, 50],
                           ema_windows: list = [12, 26],
                           rsi_window: int = 14) -> pd.DataFrame:
    """Run all indicators in one call."""
    df = compute_sma(df, windows=sma_windows, price_col=price_col)
    df = compute_ema(df, windows=ema_windows, price_col=price_col)
    df = compute_rsi(df, window=rsi_window, price_col=price_col)
    df = compute_macd(df, price_col=price_col)
    print(f"✅ Computed: SMA{sma_windows}, EMA{ema_windows}, RSI({rsi_window}), MACD(12,26,9)")
    return df
