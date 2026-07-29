"""
schemas.py
==========
Pydantic v2 validation schemas for API request objects, data rows,
and model configuration.  Falls back to plain dataclasses if pydantic
is not installed (keeps the core pipeline functional in lean environments).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import List, Optional

try:
    from pydantic import BaseModel, Field, field_validator, model_validator
    _PYDANTIC_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PYDANTIC_AVAILABLE = False

# ── Helpers ────────────────────────────────────────────────────────────────────


def _pydantic_required() -> None:  # pragma: no cover
    raise RuntimeError(
        "pydantic v2 is required for schema validation. "
        "Run: pip install 'pydantic>=2.0.0'"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Pydantic schemas (active when pydantic is installed)
# ══════════════════════════════════════════════════════════════════════════════

if _PYDANTIC_AVAILABLE:

    class NewsArticle(BaseModel):
        """
        Validated representation of a single financial news article.

        Attributes
        ----------
        headline  : Non-empty text of the news headline.
        publisher : Source publication name.
        date      : Publication datetime (UTC-aware preferred).
        stock     : Ticker symbol (e.g. 'AAPL').
        url       : Optional article URL.
        """

        headline: str = Field(..., min_length=1, max_length=2000)
        publisher: str = Field(..., min_length=1)
        date: datetime
        stock: str = Field(..., min_length=1, max_length=10)
        url: Optional[str] = None

        @field_validator("stock")
        @classmethod
        def stock_uppercase(cls, v: str) -> str:
            return v.strip().upper()

        @field_validator("headline")
        @classmethod
        def headline_not_whitespace(cls, v: str) -> str:
            stripped = v.strip()
            if not stripped:
                raise ValueError("headline must not be blank or whitespace-only")
            return stripped

    class StockDataRow(BaseModel):
        """
        Validated representation of a single OHLCV trading-day row.

        Attributes
        ----------
        date        : Trading date.
        open        : Opening price.
        high        : Session high.
        low         : Session low.
        close       : Closing price.
        adj_close   : Dividend/split-adjusted closing price.
        volume      : Share volume traded.
        daily_return: Percentage daily return (pct_change × 100).
        """

        date: date
        open: float = Field(..., gt=0)
        high: float = Field(..., gt=0)
        low: float = Field(..., gt=0)
        close: float = Field(..., gt=0)
        adj_close: float = Field(..., gt=0)
        volume: int = Field(..., ge=0)
        daily_return: Optional[float] = None  # NaN on first row

        @model_validator(mode="after")
        def high_gte_low(self) -> "StockDataRow":
            if self.high < self.low:
                raise ValueError(
                    f"high ({self.high}) must be >= low ({self.low})"
                )
            return self

    class SentimentScore(BaseModel):
        """
        VADER compound and component scores for a single text.

        All component scores (pos, neg, neu) sum to 1.0.
        compound ranges in [-1.0, 1.0].
        """

        compound: float = Field(..., ge=-1.0, le=1.0)
        pos: float = Field(..., ge=0.0, le=1.0)
        neg: float = Field(..., ge=0.0, le=1.0)
        neu: float = Field(..., ge=0.0, le=1.0)

        @model_validator(mode="after")
        def components_sum_to_one(self) -> "SentimentScore":
            total = round(self.pos + self.neg + self.neu, 4)
            if not (0.999 <= total <= 1.001):
                raise ValueError(
                    f"pos + neg + neu must sum to 1.0 (got {total})"
                )
            return self

    class BacktestParams(BaseModel):
        """
        Parameters driving the long/short sentiment strategy backtest.

        Attributes
        ----------
        ticker       : Stock ticker to backtest (e.g. 'AAPL').
        start        : Backtest start date.
        end          : Backtest end date.
        pos_threshold: Sentiment score above which → long signal.
        neg_threshold: Sentiment score below which → short signal.
        benchmark    : Comparison strategy label ('buy_hold').
        initial_capital: Starting portfolio value in USD.
        """

        ticker: str = Field(..., min_length=1, max_length=10)
        start: str = "2022-01-01"
        end: str = "2023-12-31"
        pos_threshold: float = Field(default=0.05, ge=-1.0, le=1.0)
        neg_threshold: float = Field(default=-0.05, ge=-1.0, le=1.0)
        benchmark: str = "buy_hold"
        initial_capital: float = Field(default=10_000.0, gt=0)

        @field_validator("ticker")
        @classmethod
        def ticker_uppercase(cls, v: str) -> str:
            return v.strip().upper()

        @model_validator(mode="after")
        def neg_lt_pos(self) -> "BacktestParams":
            if self.neg_threshold >= self.pos_threshold:
                raise ValueError(
                    "neg_threshold must be strictly less than pos_threshold"
                )
            return self

    class TFIDFRequest(BaseModel):
        """
        Request schema for TF-IDF keyword extraction.

        Attributes
        ----------
        headlines    : List of raw headline strings to analyse.
        n_top        : Number of top terms to return per class.
        ngram_range  : (min_n, max_n) for n-gram extraction.
        """

        headlines: List[str] = Field(..., min_length=1)
        n_top: int = Field(default=20, ge=1, le=100)
        ngram_min: int = Field(default=1, ge=1)
        ngram_max: int = Field(default=2, ge=1)

        @model_validator(mode="after")
        def ngram_order(self) -> "TFIDFRequest":
            if self.ngram_min > self.ngram_max:
                raise ValueError("ngram_min must be <= ngram_max")
            return self

else:  # pragma: no cover
    # Stub classes so imports don't break in lean environments.
    # All instantiation attempts raise a clear error.

    class _StubSchema:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _pydantic_required()

    NewsArticle = _StubSchema  # type: ignore[misc,assignment]
    StockDataRow = _StubSchema  # type: ignore[misc,assignment]
    SentimentScore = _StubSchema  # type: ignore[misc,assignment]
    BacktestParams = _StubSchema  # type: ignore[misc,assignment]
    TFIDFRequest = _StubSchema  # type: ignore[misc,assignment]
