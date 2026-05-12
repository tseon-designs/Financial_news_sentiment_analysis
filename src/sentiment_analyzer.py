"""
sentiment_analyzer.py
=====================
Applies VADER sentiment analysis to financial news headlines
and returns compound sentiment scores.
"""

import pandas as pd
import numpy as np

# VADER from NLTK
try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    import nltk
    nltk.download("vader_lexicon", quiet=True)
    nltk.download("punkt", quiet=True)
    _VADER_AVAILABLE = True
except ImportError:
    _VADER_AVAILABLE = False
    print("⚠️  NLTK not found. Run: pip install nltk")

# TextBlob as fallback
try:
    from textblob import TextBlob
    _TEXTBLOB_AVAILABLE = True
except ImportError:
    _TEXTBLOB_AVAILABLE = False


# ─────────────────────────────────────────────
# VADER (Primary Tool)
# ─────────────────────────────────────────────

def get_vader_scores(text: str) -> dict:
    """
    Return VADER sentiment scores for a single text string.

    Returns dict with keys: neg, neu, pos, compound
    compound ranges from -1.0 (most negative) to +1.0 (most positive)
    """
    if not _VADER_AVAILABLE:
        raise RuntimeError("NLTK/VADER not installed.")
    sia = SentimentIntensityAnalyzer()
    return sia.polarity_scores(str(text))


def score_headlines_vader(df: pd.DataFrame, text_col: str = "headline") -> pd.DataFrame:
    """
    Apply VADER sentiment analysis to every headline in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing headlines.
    text_col : str
        Column name of the text to analyze.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with added columns:
        - sentiment_compound  : float in [-1, 1]
        - sentiment_pos       : positive score
        - sentiment_neg       : negative score
        - sentiment_neu       : neutral score
        - sentiment_label     : 'Positive', 'Negative', or 'Neutral'
    """
    if not _VADER_AVAILABLE:
        raise RuntimeError("NLTK/VADER not installed.")

    sia = SentimentIntensityAnalyzer()
    df = df.copy()

    print(f"🔍 Scoring {len(df):,} headlines with VADER...")
    scores = df[text_col].apply(lambda x: sia.polarity_scores(str(x)))
    scores_df = pd.json_normalize(scores)

    df["sentiment_compound"] = scores_df["compound"].values
    df["sentiment_pos"] = scores_df["pos"].values
    df["sentiment_neg"] = scores_df["neg"].values
    df["sentiment_neu"] = scores_df["neu"].values
    df["sentiment_label"] = df["sentiment_compound"].apply(classify_sentiment)

    print("✅ Sentiment scoring complete.")
    print(df["sentiment_label"].value_counts().to_string())
    return df


def classify_sentiment(score: float, pos_thresh: float = 0.05, neg_thresh: float = -0.05) -> str:
    """
    Convert a VADER compound score to a human-readable label.

    Parameters
    ----------
    score : float
        VADER compound score.
    pos_thresh : float
        Threshold above which the text is 'Positive'.
    neg_thresh : float
        Threshold below which the text is 'Negative'.

    Returns
    -------
    str : 'Positive', 'Negative', or 'Neutral'
    """
    if score >= pos_thresh:
        return "Positive"
    elif score <= neg_thresh:
        return "Negative"
    else:
        return "Neutral"


# ─────────────────────────────────────────────
# TextBlob (Fallback / Comparison)
# ─────────────────────────────────────────────

def score_headlines_textblob(df: pd.DataFrame, text_col: str = "headline") -> pd.DataFrame:
    """
    Apply TextBlob sentiment analysis to every headline.

    Adds columns:
    - tb_polarity    : float in [-1, 1]  (negative → positive)
    - tb_subjectivity: float in [0, 1]   (objective → subjective)
    """
    if not _TEXTBLOB_AVAILABLE:
        raise RuntimeError("TextBlob not installed. Run: pip install textblob")

    df = df.copy()
    print(f"🔍 Scoring {len(df):,} headlines with TextBlob...")
    df["tb_polarity"] = df[text_col].apply(
        lambda x: TextBlob(str(x)).sentiment.polarity
    )
    df["tb_subjectivity"] = df[text_col].apply(
        lambda x: TextBlob(str(x)).sentiment.subjectivity
    )
    print("✅ TextBlob scoring complete.")
    return df


# ─────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────

def aggregate_daily_sentiment(
    df: pd.DataFrame,
    date_col: str = "trading_date",
    stock_col: str = "stock",
    sentiment_col: str = "sentiment_compound"
) -> pd.DataFrame:
    """
    Average sentiment scores per (date, stock) pair.

    If multiple articles were published on the same day for the same stock,
    their sentiment scores are averaged.

    Returns
    -------
    pd.DataFrame with columns: [date_col, stock_col, 'avg_sentiment',
                                 'article_count', 'sentiment_label']
    """
    grouped = (
        df.groupby([date_col, stock_col])[sentiment_col]
        .agg(avg_sentiment="mean", article_count="count")
        .reset_index()
    )
    grouped["sentiment_label"] = grouped["avg_sentiment"].apply(classify_sentiment)
    return grouped


def sentiment_summary_stats(df: pd.DataFrame, sentiment_col: str = "sentiment_compound") -> dict:
    """Return summary statistics for sentiment scores."""
    return {
        "mean": df[sentiment_col].mean(),
        "median": df[sentiment_col].median(),
        "std": df[sentiment_col].std(),
        "min": df[sentiment_col].min(),
        "max": df[sentiment_col].max(),
        "positive_pct": (df[sentiment_col] >= 0.05).mean() * 100,
        "negative_pct": (df[sentiment_col] <= -0.05).mean() * 100,
        "neutral_pct": (
            (df[sentiment_col] > -0.05) & (df[sentiment_col] < 0.05)
        ).mean() * 100,
    }
