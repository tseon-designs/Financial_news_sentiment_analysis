"""
config.py
=========
Central configuration module for the Financial News Sentiment Analysis project.

All magic numbers, hardcoded paths, and default parameters are defined here.
Import from this module instead of repeating literals across the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict

# ── Project Root ───────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# ── Directory Paths ────────────────────────────────────────────────────────────
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

# ── Default File Paths ─────────────────────────────────────────────────────────
DEFAULT_NEWS_CSV: Path = RAW_DATA_DIR / "news_data.csv"
SAMPLE_PARQUET: Path = PROCESSED_DATA_DIR / "sample_news_prices.parquet"


# ── Sentiment Thresholds ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class SentimentThresholds:
    """
    VADER compound score classification boundaries.

    compound >= pos_threshold  → 'Positive'
    compound <= neg_threshold  → 'Negative'
    otherwise                  → 'Neutral'
    """

    pos_threshold: float = 0.05
    neg_threshold: float = -0.05

    def __post_init__(self) -> None:
        if not (-1.0 <= self.neg_threshold < self.pos_threshold <= 1.0):
            raise ValueError(
                "Thresholds must satisfy: -1 ≤ neg_threshold < pos_threshold ≤ 1. "
                f"Got neg={self.neg_threshold}, pos={self.pos_threshold}"
            )


DEFAULT_SENTIMENT_THRESHOLDS = SentimentThresholds()


# ── Technical Indicator Parameters ────────────────────────────────────────────

@dataclass(frozen=True)
class TechnicalIndicatorParams:
    """Default window parameters for all technical indicators."""

    sma_windows: List[int] = field(default_factory=lambda: [20, 50])
    ema_windows: List[int] = field(default_factory=lambda: [12, 26])
    rsi_window: int = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    price_col: str = "Close"


DEFAULT_INDICATOR_PARAMS = TechnicalIndicatorParams()

# RSI boundary constants (used in visualizations & explainability)
RSI_OVERBOUGHT: float = DEFAULT_INDICATOR_PARAMS.rsi_overbought
RSI_OVERSOLD: float = DEFAULT_INDICATOR_PARAMS.rsi_oversold


# ── Market / Data Configuration ────────────────────────────────────────────────

@dataclass(frozen=True)
class DataConfig:
    """Default market data parameters."""

    default_tickers: List[str] = field(
        default_factory=lambda: ["AAPL", "TSLA", "AMZN", "GOOGL", "MSFT"]
    )
    default_start_date: str = "2019-01-01"
    default_end_date: str = "2023-12-31"
    yfinance_max_retries: int = 3
    yfinance_retry_backoff_base: float = 2.0   # seconds; doubles each retry
    yfinance_timeout: int = 30                  # seconds per request


DEFAULT_DATA_CONFIG = DataConfig()

# Backwards-compatible column name for adjusted close (yfinance ≥ 0.2.43 uses 'Close')
ADJ_CLOSE_CANDIDATES: List[str] = ["Adj Close", "Close"]


# ── App / Streamlit Configuration ──────────────────────────────────────────────

@dataclass(frozen=True)
class AppConfig:
    """Streamlit app layout and caching parameters."""

    page_title: str = "QuantSentinel — Financial Sentiment Terminal"
    page_icon: str = "📈"
    layout: str = "wide"
    cache_ttl_seconds: int = 3600           # 1 hour cache for all yfinance fetches
    max_tickers_input: int = 10
    default_ticker: str = "AAPL"
    default_start: str = "2022-01-01"
    default_end: str = "2023-12-31"


DEFAULT_APP_CONFIG = AppConfig()


# ── Visualisation Color Palette ────────────────────────────────────────────────

COLORS: Dict[str, str] = {
    "positive": "#2ecc71",       # green
    "negative": "#e74c3c",       # red
    "neutral": "#95a5a6",        # grey
    "primary": "#3498db",        # blue
    "dark": "#2c3e50",           # dark navy
    "accent": "#9b59b6",         # purple
    "warning": "#f39c12",        # amber
    "background": "#0e1117",     # Streamlit dark bg
    "surface": "#1a1f2e",        # card background
    "overbought": "#e74c3c",     # RSI overbought
    "oversold": "#2ecc71",       # RSI oversold
}


# ── Column Schemas ─────────────────────────────────────────────────────────────
# Expected column sets per DataFrame type — used for validation in loaders.

REQUIRED_NEWS_COLUMNS: set = {"headline", "publisher", "date", "stock"}

REQUIRED_STOCK_COLUMNS: set = {"Date", "Open", "High", "Low", "Close", "Volume"}

SENTIMENT_OUTPUT_COLUMNS: List[str] = [
    "sentiment_compound",
    "sentiment_pos",
    "sentiment_neg",
    "sentiment_neu",
    "sentiment_label",
]

DAILY_SENTIMENT_COLUMNS: List[str] = [
    "avg_sentiment",
    "article_count",
    "sentiment_label",
]


# ── Sample Data Generation ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class SampleDataConfig:
    """Parameters for synthetic data generation."""

    n_articles: int = 5_000
    tickers: List[str] = field(
        default_factory=lambda: ["AAPL", "TSLA", "AMZN", "GOOGL", "MSFT"]
    )
    start_date: str = "2019-01-01"
    end_date: str = "2023-12-31"
    n_stock_days: int = 1_200
    random_seed: int = 42
    initial_price: float = 150.0
    daily_drift: float = 0.0003
    daily_volatility: float = 0.015


DEFAULT_SAMPLE_CONFIG = SampleDataConfig()
