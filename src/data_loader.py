"""
data_loader.py
==============
Handles loading, validation, and cleaning of both the
financial news dataset and historical stock price data.

Hardened for production use:
  - Imports constants from src/config.py (no magic numbers)
  - Custom MarketClosureError for empty yfinance responses
  - Exponential back-off retry wrapper for yfinance rate limits
  - Adj Close / Close compatibility shim for yfinance >= 0.2.43
  - Full PEP 484 type annotations on all signatures
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import (
    ADJ_CLOSE_CANDIDATES,
    DEFAULT_DATA_CONFIG,
    REQUIRED_NEWS_COLUMNS,
    REQUIRED_STOCK_COLUMNS,
    DataConfig,
)

logger = logging.getLogger(__name__)


# ── Custom Exceptions ──────────────────────────────────────────────────────────

class MarketClosureError(ValueError):
    """
    Raised when yfinance returns an empty DataFrame, which can happen due to:
      - An invalid ticker symbol
      - A date range falling entirely on market holidays/weekends
      - A temporary yfinance API outage
    """


class DataValidationError(ValueError):
    """Raised when a loaded DataFrame is missing required columns."""


# ── Internal Helpers ───────────────────────────────────────────────────────────

def _get_adj_close_col(df: pd.DataFrame) -> str:
    """
    Return the name of the adjusted-close column in a yfinance DataFrame.

    yfinance >= 0.2.43 no longer returns 'Adj Close' as a separate column;
    instead 'Close' is already split/dividend adjusted.  This shim checks for
    both to stay compatible with older and newer versions.

    Parameters
    ----------
    df : pd.DataFrame
        Stock price DataFrame from yfinance.

    Returns
    -------
    str
        Column name to use as the adjusted close price.

    Raises
    ------
    DataValidationError
        If neither candidate column is found.
    """
    for col in ADJ_CLOSE_CANDIDATES:
        if col in df.columns:
            return col
    raise DataValidationError(
        f"Could not find an adjusted-close column. "
        f"Searched for: {ADJ_CLOSE_CANDIDATES}. "
        f"Columns present: {list(df.columns)}"
    )


def _yfinance_download_with_retry(
    ticker: str,
    start: str,
    end: str,
    config: DataConfig = DEFAULT_DATA_CONFIG,
) -> pd.DataFrame:
    """
    Download stock data from Yahoo Finance with exponential back-off retries.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol.
    start : str
        Start date ('YYYY-MM-DD').
    end : str
        End date ('YYYY-MM-DD').
    config : DataConfig
        Data configuration dataclass supplying retry settings.

    Returns
    -------
    pd.DataFrame
        Raw yfinance OHLCV DataFrame.

    Raises
    ------
    MarketClosureError
        If all retries are exhausted and no data was returned.
    """
    last_error: Optional[Exception] = None
    for attempt in range(1, config.yfinance_max_retries + 1):
        try:
            df = yf.download(ticker, start=start, end=end, progress=False)
            if not df.empty:
                return df
            logger.warning(
                "yfinance returned empty DataFrame for %s (attempt %d/%d).",
                ticker, attempt, config.yfinance_max_retries,
            )
        except Exception as exc:
            last_error = exc
            logger.warning(
                "yfinance download error for %s (attempt %d/%d): %s",
                ticker, attempt, config.yfinance_max_retries, exc,
            )

        if attempt < config.yfinance_max_retries:
            wait = config.yfinance_retry_backoff_base ** (attempt - 1)
            logger.info("Retrying in %.1f seconds …", wait)
            time.sleep(wait)

    raise MarketClosureError(
        f"No data returned for ticker '{ticker}' after "
        f"{config.yfinance_max_retries} attempts. "
        f"Check the symbol, date range, and your internet connection. "
        f"Last error: {last_error}"
    )


# ── News Data ──────────────────────────────────────────────────────────────────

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

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist at ``filepath``.
    DataValidationError
        If required columns are missing from the CSV.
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
    missing = REQUIRED_NEWS_COLUMNS - set(df.columns)
    if missing:
        raise DataValidationError(
            f"Missing required columns in news CSV: {missing}. "
            f"Columns found: {list(df.columns)}"
        )

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    n_bad_dates = df["date"].isna().sum()
    if n_bad_dates > 0:
        logger.warning("Dropped %d rows with unparseable dates.", n_bad_dates)
    df = df.dropna(subset=["date"])

    if df.empty:
        raise DataValidationError(
            "No rows remain after date parsing. Check the 'date' column format."
        )

    # Strip whitespace from string columns
    for col in ["headline", "publisher", "stock"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Remove rows with empty or whitespace-only headlines
    df = df[df["headline"].str.len() > 0].reset_index(drop=True)
    df = df[df["headline"].str.strip().str.len() > 0].reset_index(drop=True)

    # Add convenience columns
    df["date_only"] = df["date"].dt.date
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.day_name()
    df["hour"] = df["date"].dt.hour
    df["headline_length"] = df["headline"].str.len()
    df["word_count"] = df["headline"].str.split().str.len()

    logger.info(
        "Loaded %d news articles | Date range: %s → %s",
        len(df), df["date"].min().date(), df["date"].max().date(),
    )
    print(
        f"[OK] Loaded {len(df):,} news articles | Date range: "
        f"{df['date'].min().date()} → {df['date'].max().date()}"
    )
    return df


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame summarising missing values per column."""
    total = len(df)
    missing = df.isnull().sum()
    pct = (missing / total * 100).round(2)
    return pd.DataFrame(
        {"missing_count": missing, "missing_pct": pct}
    ).query("missing_count > 0").sort_values("missing_pct", ascending=False)


# ── Stock Price Data ───────────────────────────────────────────────────────────

def load_stock_data(
    ticker: str,
    start: str = DEFAULT_DATA_CONFIG.default_start_date,
    end: Optional[str] = None,
    save_path: Optional[str] = None,
    config: DataConfig = DEFAULT_DATA_CONFIG,
) -> pd.DataFrame:
    """
    Download historical OHLCV stock data from Yahoo Finance.

    Handles rate-limit retries, multi-level column flattening, and the
    'Adj Close' vs 'Close' API change in yfinance >= 0.2.43.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol (e.g. 'AAPL').
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str, optional
        End date in 'YYYY-MM-DD' format. Defaults to today.
    save_path : str, optional
        If given, saves the resulting DataFrame as CSV to this path.
    config : DataConfig
        Data configuration controlling retry behaviour.

    Returns
    -------
    pd.DataFrame
        Stock price DataFrame with clean column names and a 'Daily_Return' column.

    Raises
    ------
    MarketClosureError
        If yfinance returns no data after all retries.
    """
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    print(f"[DL] Downloading {ticker} from {start} to {end} …")
    df = _yfinance_download_with_retry(ticker, start=start, end=end, config=config)

    # Flatten multi-level columns if present (yfinance multi-ticker downloads)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    if "Date" not in df.columns:
        df.index.name = "Date"
        df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"])

    # Resolve adjusted close column (compatible with old & new yfinance)
    adj_col = _get_adj_close_col(df)
    df["Adj Close"] = df[adj_col]  # normalise to canonical name

    # Compute daily return
    df["Daily_Return"] = df["Adj Close"].pct_change() * 100

    # Drop rows where Adj Close is NaN
    n_dropped = df["Adj Close"].isna().sum()
    if n_dropped > 0:
        logger.warning("Dropped %d rows with NaN Adj Close for %s.", n_dropped, ticker)
    df = df.dropna(subset=["Adj Close"]).reset_index(drop=True)

    print(
        f"[OK] {ticker}: {len(df):,} trading days | "
        f"{df['Date'].min().date()} → {df['Date'].max().date()}"
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"💾 Saved to {save_path}")

    return df


def load_multiple_stocks(
    tickers: List[str],
    start: str = DEFAULT_DATA_CONFIG.default_start_date,
    end: Optional[str] = None,
    config: DataConfig = DEFAULT_DATA_CONFIG,
) -> Dict[str, pd.DataFrame]:
    """
    Download data for multiple tickers.

    Parameters
    ----------
    tickers : List[str]
        List of ticker symbols.
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str, optional
        End date in 'YYYY-MM-DD' format. Defaults to today.
    config : DataConfig
        Data configuration controlling retry behaviour.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Mapping of {ticker: DataFrame}.  Failed tickers are skipped
        with a warning rather than raising an exception.
    """
    result: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        try:
            result[ticker] = load_stock_data(ticker, start=start, end=end, config=config)
        except (MarketClosureError, DataValidationError) as exc:
            logger.warning("Failed to load %s: %s", ticker, exc)
            print(f"[WARN]  Failed to load {ticker}: {exc}")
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
        Sorted stock DataFrame with a 'Daily_Return' column added.
    """
    df = pd.read_csv(filepath, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    adj_col = _get_adj_close_col(df)
    df["Adj Close"] = df[adj_col]
    df["Daily_Return"] = df["Adj Close"].pct_change() * 100
    return df


def align_dates_to_trading_days(
    df: pd.DataFrame,
    date_col: str = "date_only",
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

    def _next_trading_day(d: pd.Timestamp) -> "date":
        """Advance to Monday if the date falls on a weekend."""
        while d.weekday() >= 5:  # 5 = Saturday, 6 = Sunday
            d += timedelta(days=1)
        return d.date()

    df["trading_date"] = df[date_col].apply(_next_trading_day)
    return df
