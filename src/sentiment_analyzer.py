"""
sentiment_analyzer.py
=====================
Applies VADER sentiment analysis to financial news headlines
and returns compound sentiment scores.

Hardened for production use:
  - Imports thresholds from src/config.py
  - Defensive guards for NaN, None, empty string, and non-string inputs
  - Full PEP 484 type annotations
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_SENTIMENT_THRESHOLDS,
    DAILY_SENTIMENT_COLUMNS,
    SENTIMENT_OUTPUT_COLUMNS,
    SentimentThresholds,
)

logger = logging.getLogger(__name__)

# ── VADER (Primary Tool) ───────────────────────────────────────────────────────
try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    import nltk

    nltk.download("vader_lexicon", quiet=True)
    nltk.download("punkt", quiet=True)
    _VADER_AVAILABLE = True
except ImportError:
    _VADER_AVAILABLE = False
    logger.warning("NLTK not found. Run: pip install nltk")
    print("[WARN]  NLTK not found. Run: pip install nltk")

# ── TextBlob (Fallback / Comparison) ──────────────────────────────────────────
try:
    from textblob import TextBlob

    _TEXTBLOB_AVAILABLE = True
except ImportError:
    _TEXTBLOB_AVAILABLE = False


# ── Helpers ────────────────────────────────────────────────────────────────────

def _safe_str(text: object) -> str:
    """
    Coerce an arbitrary value to a clean string suitable for sentiment scoring.

    Handles None, NaN, numeric types, and leading/trailing whitespace.
    Returns an empty string for unrecoverable inputs so the pipeline does not
    crash on malformed headlines.
    """
    if text is None:
        return ""
    if isinstance(text, float) and np.isnan(text):
        return ""
    return str(text).strip()


# ── VADER ──────────────────────────────────────────────────────────────────────

def get_vader_scores(
    text: object,
    thresholds: SentimentThresholds = DEFAULT_SENTIMENT_THRESHOLDS,
) -> Dict[str, float]:
    """
    Return VADER sentiment scores for a single text string.

    Parameters
    ----------
    text : object
        Input text (headline, sentence, etc.).  Any non-string type is
        coerced safely via ``_safe_str``.
    thresholds : SentimentThresholds
        Classification thresholds (unused here, kept for API consistency).

    Returns
    -------
    Dict[str, float]
        Keys: ``neg``, ``neu``, ``pos``, ``compound``.
        ``compound`` ranges from -1.0 (most negative) to +1.0 (most positive).

    Raises
    ------
    RuntimeError
        If NLTK / VADER is not installed.
    """
    if not _VADER_AVAILABLE:
        raise RuntimeError(
            "NLTK/VADER not installed. Run: pip install nltk"
        )
    sia = SentimentIntensityAnalyzer()
    clean = _safe_str(text)
    return sia.polarity_scores(clean)


def score_headlines_vader(
    df: pd.DataFrame,
    text_col: str = "headline",
    thresholds: SentimentThresholds = DEFAULT_SENTIMENT_THRESHOLDS,
) -> pd.DataFrame:
    """
    Apply VADER sentiment analysis to every headline in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing headlines.
    text_col : str
        Column name of the text to analyse.
    thresholds : SentimentThresholds
        Classification thresholds imported from ``config.py``.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with added columns (see ``SENTIMENT_OUTPUT_COLUMNS``):
        - sentiment_compound  : float in [-1, 1]
        - sentiment_pos       : positive score
        - sentiment_neg       : negative score
        - sentiment_neu       : neutral score
        - sentiment_label     : 'Positive', 'Negative', or 'Neutral'

    Raises
    ------
    RuntimeError
        If NLTK / VADER is not installed.
    KeyError
        If ``text_col`` is not present in ``df``.
    """
    if not _VADER_AVAILABLE:
        raise RuntimeError("NLTK/VADER not installed.")

    if text_col not in df.columns:
        raise KeyError(
            f"Column '{text_col}' not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )

    sia = SentimentIntensityAnalyzer()
    df = df.copy()

    print(f"[Search] Scoring {len(df):,} headlines with VADER…")
    scores = df[text_col].apply(lambda x: sia.polarity_scores(_safe_str(x)))
    scores_df = pd.json_normalize(scores)

    df["sentiment_compound"] = scores_df["compound"].values
    df["sentiment_pos"] = scores_df["pos"].values
    df["sentiment_neg"] = scores_df["neg"].values
    df["sentiment_neu"] = scores_df["neu"].values
    df["sentiment_label"] = df["sentiment_compound"].apply(
        lambda s: classify_sentiment(s, thresholds=thresholds)
    )

    print("[OK] Sentiment scoring complete.")
    print(df["sentiment_label"].value_counts().to_string())
    return df


def classify_sentiment(
    score: float,
    pos_thresh: Optional[float] = None,
    neg_thresh: Optional[float] = None,
    thresholds: SentimentThresholds = DEFAULT_SENTIMENT_THRESHOLDS,
) -> str:
    """
    Convert a VADER compound score to a human-readable label.

    Parameters
    ----------
    score : float
        VADER compound score in [-1, 1].
    pos_thresh : float, optional
        Threshold above which the text is 'Positive'.
        If not provided, uses ``thresholds.pos_threshold``.
    neg_thresh : float, optional
        Threshold below which the text is 'Negative'.
        If not provided, uses ``thresholds.neg_threshold``.
    thresholds : SentimentThresholds
        Config-driven defaults (used when pos/neg_thresh are None).

    Returns
    -------
    str
        One of: 'Positive', 'Negative', 'Neutral'.
    """
    # Handle NaN / None gracefully
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return "Neutral"

    _pos = pos_thresh if pos_thresh is not None else thresholds.pos_threshold
    _neg = neg_thresh if neg_thresh is not None else thresholds.neg_threshold

    if score >= _pos:
        return "Positive"
    elif score <= _neg:
        return "Negative"
    else:
        return "Neutral"


# ── TextBlob (Fallback) ────────────────────────────────────────────────────────

def score_headlines_textblob(
    df: pd.DataFrame,
    text_col: str = "headline",
) -> pd.DataFrame:
    """
    Apply TextBlob sentiment analysis to every headline.

    Adds columns:
      - tb_polarity    : float in [-1, 1]  (negative → positive)
      - tb_subjectivity: float in [0, 1]   (objective → subjective)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing headlines.
    text_col : str
        Column name of the text to analyse.

    Returns
    -------
    pd.DataFrame
        DataFrame with TextBlob polarity and subjectivity columns added.

    Raises
    ------
    RuntimeError
        If TextBlob is not installed.
    """
    if not _TEXTBLOB_AVAILABLE:
        raise RuntimeError(
            "TextBlob not installed. Run: pip install textblob"
        )
    df = df.copy()
    print(f"[Search] Scoring {len(df):,} headlines with TextBlob…")
    df["tb_polarity"] = df[text_col].apply(
        lambda x: TextBlob(_safe_str(x)).sentiment.polarity
    )
    df["tb_subjectivity"] = df[text_col].apply(
        lambda x: TextBlob(_safe_str(x)).sentiment.subjectivity
    )
    print("[OK] TextBlob scoring complete.")
    return df


# ── Aggregation ────────────────────────────────────────────────────────────────

def aggregate_daily_sentiment(
    df: pd.DataFrame,
    date_col: str = "trading_date",
    stock_col: str = "stock",
    sentiment_col: str = "sentiment_compound",
    thresholds: SentimentThresholds = DEFAULT_SENTIMENT_THRESHOLDS,
) -> pd.DataFrame:
    """
    Average sentiment scores per (date, stock) pair.

    If multiple articles were published on the same day for the same stock,
    their sentiment scores are averaged.

    Parameters
    ----------
    df : pd.DataFrame
        Scored headlines DataFrame.
    date_col : str
        Column containing aligned trading dates.
    stock_col : str
        Column containing ticker symbols.
    sentiment_col : str
        Column containing VADER compound scores.
    thresholds : SentimentThresholds
        Classification thresholds for labelling daily averages.

    Returns
    -------
    pd.DataFrame
        Columns: [date_col, stock_col, 'avg_sentiment',
                  'article_count', 'sentiment_label']
    """
    grouped = (
        df.groupby([date_col, stock_col])[sentiment_col]
        .agg(avg_sentiment="mean", article_count="count")
        .reset_index()
    )
    grouped["sentiment_label"] = grouped["avg_sentiment"].apply(
        lambda s: classify_sentiment(s, thresholds=thresholds)
    )
    return grouped


def sentiment_summary_stats(
    df: pd.DataFrame,
    sentiment_col: str = "sentiment_compound",
    thresholds: SentimentThresholds = DEFAULT_SENTIMENT_THRESHOLDS,
) -> Dict[str, float]:
    """
    Return summary statistics for sentiment scores.

    Parameters
    ----------
    df : pd.DataFrame
        Scored DataFrame containing the sentiment column.
    sentiment_col : str
        Column name of the VADER compound scores.
    thresholds : SentimentThresholds
        Thresholds used to compute positive/negative/neutral percentages.

    Returns
    -------
    Dict[str, float]
        Summary stats including mean, median, std, min, max, and
        label distribution percentages.
    """
    pos_t = thresholds.pos_threshold
    neg_t = thresholds.neg_threshold
    series = df[sentiment_col].dropna()

    return {
        "mean": series.mean(),
        "median": series.median(),
        "std": series.std(),
        "min": series.min(),
        "max": series.max(),
        "positive_pct": (series >= pos_t).mean() * 100,
        "negative_pct": (series <= neg_t).mean() * 100,
        "neutral_pct": ((series > neg_t) & (series < pos_t)).mean() * 100,
    }
