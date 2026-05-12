"""
data_loader.py
==============
Handles loading, validation, and cleaning of both the
financial news dataset and historical stock price data.
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta


# ─────────────────────────────────────────────
# NEWS DATA
# ─────────────────────────────────────────────

def load_news_data(filepath: str) -> pd.DataFrame:
    """
    Load the FNSPID financial news CSV file.

    Expected columns: headline, url, publisher, date, stock

    Parameters
    ----------
    filepath : str
        Path to the news CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned and typed news DataFrame.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"News data file not found at: {filepath}\n"
            "Place your raw CSV in data/raw/news_data.csv"
        )

    df = pd.read_csv(filepath)

    # Normalize column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Required columns check
    required = {"headline", "publisher", "date", "stock"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])

    # Strip whitespace from string columns
    for col in ["headline", "publisher", "stock"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Remove rows with empty headlines
    df = df[df["headline"].str.len() > 0].reset_index(drop=True)

    # Add convenience columns
    df["date_only"] = df["date"].dt.date
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.day_name()
    df["hour"] = df["date"].dt.hour
    df["headline_length"] = df["headline"].str.len()
    df["word_count"] = df["headline"].str.split().str.len()

    print(f"✅ Loaded {len(df):,} news articles | Date range: "
          f"{df['date'].min().date()} → {df['date'].max().date()}")
    return df


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame summarising missing values per column."""
    total = len(df)
    missing = df.isnull().sum()
    pct = (missing / total * 100).round(2)
    return pd.DataFrame({
        "missing_count": missing,
        "missing_pct": pct
    }).query("missing_count > 0").sort_values("missing_pct", ascending=False)


# ─────────────────────────────────────────────
# STOCK PRICE DATA
# ─────────────────────────────────────────────

def load_stock_data(
    ticker: str,
    start: str = "2019-01-01",
    end: str = None,
    save_path: str = None
) -> pd.DataFrame:
    """
    Download historical OHLCV stock data from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol (e.g. 'AAPL').
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str
        End date in 'YYYY-MM-DD' format. Defaults to today.
    save_path : str
        Optional. If given, saves the CSV to this path.

    Returns
    -------
    pd.DataFrame
        Stock price DataFrame with clean column names.
    """
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    print(f"📥 Downloading {ticker} from {start} to {end} ...")
    df = yf.download(ticker, start=start, end=end, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. "
                         "Check the symbol and date range.")

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    df.index.name = "Date"
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"])

    # Compute daily return
    df["Daily_Return"] = df["Adj Close"].pct_change() * 100

    # Drop rows where Adj Close is NaN
    df = df.dropna(subset=["Adj Close"]).reset_index(drop=True)

    print(f"✅ {ticker}: {len(df):,} trading days | "
          f"{df['Date'].min().date()} → {df['Date'].max().date()}")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"💾 Saved to {save_path}")

    return df


def load_multiple_stocks(
    tickers: list,
    start: str = "2019-01-01",
    end: str = None
) -> dict:
    """
    Download data for multiple tickers.

    Returns
    -------
    dict
        {ticker: pd.DataFrame} mapping.
    """
    result = {}
    for ticker in tickers:
        try:
            result[ticker] = load_stock_data(ticker, start=start, end=end)
        except Exception as e:
            print(f"⚠️  Failed to load {ticker}: {e}")
    return result


def load_stock_from_csv(filepath: str) -> pd.DataFrame:
    """
    Load a pre-saved stock CSV file.

    Parameters
    ----------
    filepath : str
        Path to CSV file with columns: Date, Open, High, Low, Close,
        Adj Close, Volume.

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_csv(filepath, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df["Daily_Return"] = df["Adj Close"].pct_change() * 100
    return df


def align_dates_to_trading_days(
    df: pd.DataFrame,
    date_col: str = "date_only"
) -> pd.DataFrame:
    """
    Move weekend/holiday dates to the next trading weekday (Mon–Fri).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a date column.
    date_col : str
        Column name holding date values (date objects or strings).

    Returns
    -------
    pd.DataFrame
        DataFrame with a new column 'trading_date'.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    def next_trading_day(d):
        """Advance to Monday if weekend."""
        while d.weekday() >= 5:  # 5=Sat, 6=Sun
            d += timedelta(days=1)
        return d.date()

    df["trading_date"] = df[date_col].apply(next_trading_day)
    return df
