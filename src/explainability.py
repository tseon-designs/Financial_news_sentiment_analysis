"""
explainability.py
=================
Model explainability and interpretability module for the
Financial News Sentiment Analysis pipeline.

Provides two complementary attribution methods:
  1. TF-IDF driver extraction — always available (scikit-learn)
  2. SHAP token-level attribution — optional (requires shap + C++ compiler)

Key functions
-------------
extract_tfidf_drivers        : Top TF-IDF terms per sentiment class
explain_single_headline      : Word-level contribution dict for one headline
compute_shap_values          : SHAP attribution (gated behind _SHAP_AVAILABLE)
plot_feature_importance      : Horizontal bar chart coloured by sentiment class
plot_signal_decomposition    : RSI zones + sentiment heatmap overlay
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

from src.config import COLORS, RSI_OVERBOUGHT, RSI_OVERSOLD

logger = logging.getLogger(__name__)

# ── Optional deps ──────────────────────────────────────────────────────────────
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import LabelEncoder

    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn not installed. Run: pip install scikit-learn")

try:
    import shap

    _SHAP_AVAILABLE = True
except (ImportError, Exception):
    _SHAP_AVAILABLE = False
    logger.info(
        "shap not available — SHAP attribution disabled. "
        "TF-IDF attribution will be used as the fallback."
    )

try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    import nltk

    nltk.download("vader_lexicon", quiet=True)
    _VADER_AVAILABLE = True
except ImportError:
    _VADER_AVAILABLE = False


# ── Text Preprocessing ─────────────────────────────────────────────────────────

def _clean_for_tfidf(text: str) -> str:
    """Lowercase and strip punctuation for TF-IDF input."""
    import re

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ── TF-IDF Driver Extraction ───────────────────────────────────────────────────

def extract_tfidf_drivers(
    headlines: pd.Series,
    sentiment_labels: pd.Series,
    n_top: int = 20,
    ngram_range: Tuple[int, int] = (1, 2),
) -> pd.DataFrame:
    """
    Extract the top TF-IDF terms that drive each sentiment class.

    For each class (Positive / Negative / Neutral), computes the mean
    TF-IDF score across all documents in that class and returns the top-N
    terms ordered by importance.

    Parameters
    ----------
    headlines : pd.Series
        Raw headline strings.
    sentiment_labels : pd.Series
        Corresponding sentiment labels ('Positive', 'Negative', 'Neutral').
    n_top : int
        Number of top terms to return per class.
    ngram_range : Tuple[int, int]
        (min_n, max_n) for n-gram extraction.

    Returns
    -------
    pd.DataFrame
        Columns: term, tfidf_score, sentiment_class.
        Sorted by tfidf_score descending within each class.

    Raises
    ------
    RuntimeError
        If scikit-learn is not installed.
    ValueError
        If ``headlines`` and ``sentiment_labels`` have different lengths.
    """
    if not _SKLEARN_AVAILABLE:
        raise RuntimeError(
            "scikit-learn is required for TF-IDF extraction. "
            "Run: pip install scikit-learn"
        )

    if len(headlines) != len(sentiment_labels):
        raise ValueError(
            f"headlines ({len(headlines)}) and sentiment_labels "
            f"({len(sentiment_labels)}) must have the same length."
        )

    cleaned = headlines.apply(_clean_for_tfidf)
    classes = sentiment_labels.unique()

    vectorizer = TfidfVectorizer(
        max_features=1000,
        stop_words="english",
        ngram_range=ngram_range,
    )
    tfidf_matrix = vectorizer.fit_transform(cleaned)
    feature_names = vectorizer.get_feature_names_out()

    results: List[Dict] = []
    for cls in classes:
        mask = (sentiment_labels == cls).values
        if mask.sum() == 0:
            continue
        class_matrix = tfidf_matrix[mask]
        mean_scores = class_matrix.mean(axis=0).A1
        top_idx = mean_scores.argsort()[::-1][:n_top]
        for idx in top_idx:
            results.append(
                {
                    "term": feature_names[idx],
                    "tfidf_score": float(mean_scores[idx]),
                    "sentiment_class": cls,
                }
            )

    df_out = pd.DataFrame(results)
    if not df_out.empty:
        df_out = df_out.sort_values(
            ["sentiment_class", "tfidf_score"], ascending=[True, False]
        ).reset_index(drop=True)
    return df_out


def explain_single_headline(
    headline: str,
    n_words: int = 10,
) -> Dict[str, float]:
    """
    Return a word-level sentiment contribution dictionary for a single headline.

    Uses VADER's polarity_scores on individual tokens as a lightweight
    local attribution method.  Each word's compound score represents its
    marginal contribution to the overall headline sentiment.

    Parameters
    ----------
    headline : str
        The financial news headline to explain.
    n_words : int
        Maximum number of contributing words to return.

    Returns
    -------
    Dict[str, float]
        {word: vader_compound_score} for the top contributing words,
        sorted by absolute score descending.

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
    words = str(headline).split()

    word_scores: Dict[str, float] = {}
    for word in words:
        clean_word = word.strip(".,!?;:\"'()")
        if len(clean_word) < 2:
            continue
        score = sia.polarity_scores(clean_word)["compound"]
        if score != 0.0:
            word_scores[clean_word] = score

    # Sort by absolute contribution, return top-N
    sorted_words = sorted(word_scores.items(), key=lambda x: abs(x[1]), reverse=True)
    return dict(sorted_words[:n_words])


# ── SHAP Attribution (optional) ────────────────────────────────────────────────

def compute_shap_values(
    texts: List[str],
    model_pipeline: object = None,
) -> Optional[object]:
    """
    Compute SHAP token-level attribution values.

    This function is a no-op placeholder when SHAP is not installed,
    returning None so the calling code can gracefully fall back to TF-IDF.

    Parameters
    ----------
    texts : List[str]
        List of headline strings.
    model_pipeline : object, optional
        A fitted sklearn Pipeline with a ``predict_proba`` method.
        If None and SHAP is available, raises ValueError.

    Returns
    -------
    shap.Explanation or None
        SHAP values object if shap is installed, else None.

    Notes
    -----
    Requires ``shap >= 0.44`` and a C++ compiler (MSVC on Windows).
    """
    if not _SHAP_AVAILABLE:
        logger.info(
            "SHAP not available. Returning None — "
            "TF-IDF attribution is being used instead."
        )
        return None

    if model_pipeline is None:
        raise ValueError(
            "A fitted sklearn Pipeline with predict_proba is required for SHAP."
        )

    explainer = shap.Explainer(model_pipeline.predict_proba, texts)
    shap_values = explainer(texts)
    return shap_values


# ── Visualisations ─────────────────────────────────────────────────────────────

def plot_feature_importance(
    drivers_df: pd.DataFrame,
    top_n: int = 15,
    save_path: Optional[str] = None,
) -> None:
    """
    Horizontal bar chart of TF-IDF feature importance, coloured by sentiment class.

    Parameters
    ----------
    drivers_df : pd.DataFrame
        Output of ``extract_tfidf_drivers``.
        Expected columns: term, tfidf_score, sentiment_class.
    top_n : int
        Number of top terms to display per class.
    save_path : str, optional
        File path to save the figure. If None, only displays.
    """
    classes = drivers_df["sentiment_class"].unique()
    n_classes = len(classes)
    fig, axes = plt.subplots(
        1, n_classes, figsize=(6 * n_classes, 8), constrained_layout=True
    )

    if n_classes == 1:
        axes = [axes]

    class_colors = {
        "Positive": COLORS["positive"],
        "Negative": COLORS["negative"],
        "Neutral": COLORS["neutral"],
    }

    for ax, cls in zip(axes, sorted(classes)):
        subset = (
            drivers_df[drivers_df["sentiment_class"] == cls]
            .nlargest(top_n, "tfidf_score")
            .sort_values("tfidf_score")
        )
        color = class_colors.get(cls, COLORS["primary"])
        ax.barh(subset["term"], subset["tfidf_score"], color=color, alpha=0.85)
        ax.set_xlabel("Mean TF-IDF Score", fontsize=11)
        ax.set_title(f"{cls} Sentiment\nTop {top_n} Drivers", fontsize=12, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "TF-IDF Feature Importance by Sentiment Class",
        fontsize=14, fontweight="bold", y=1.02,
    )

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_signal_decomposition(
    merged_df: pd.DataFrame,
    ticker: str = "",
    date_col: str = "trading_date",
    sentiment_col: str = "avg_sentiment",
    rsi_col: Optional[str] = None,
    return_col: str = "Daily_Return",
    save_path: Optional[str] = None,
) -> None:
    """
    Visual signal decomposition showing how sentiment interacts with RSI.

    Creates a 3-panel figure:
      Panel 1 — Cumulative sentiment heatmap timeline
      Panel 2 — RSI with overbought/oversold zones highlighted
      Panel 3 — Daily return bars coloured by sentiment direction

    Parameters
    ----------
    merged_df : pd.DataFrame
        Merged sentiment + stock data DataFrame.
    ticker : str
        Stock ticker label for the chart title.
    date_col : str
        Column containing trading dates.
    sentiment_col : str
        Column containing average daily sentiment scores.
    rsi_col : str, optional
        Column containing RSI values.  If None, the RSI panel is skipped.
    return_col : str
        Column containing daily return percentages.
    save_path : str, optional
        File path to save the figure. If None, only displays.
    """
    df = merged_df.copy().sort_values(date_col)
    has_rsi = rsi_col is not None and rsi_col in df.columns

    n_panels = 3 if has_rsi else 2
    fig, axes = plt.subplots(
        n_panels, 1, figsize=(14, 4 * n_panels), sharex=True, constrained_layout=True
    )

    # ── Panel 1: Sentiment heatmap timeline ──
    ax1 = axes[0]
    sentiment_vals = df[sentiment_col].values
    bar_colors = [
        COLORS["positive"] if v >= 0.05 else COLORS["negative"] if v <= -0.05
        else COLORS["neutral"]
        for v in sentiment_vals
    ]
    ax1.bar(df[date_col], sentiment_vals, color=bar_colors, alpha=0.8, width=1)
    ax1.axhline(0.05, color=COLORS["positive"], linewidth=0.8, linestyle="--", alpha=0.5)
    ax1.axhline(-0.05, color=COLORS["negative"], linewidth=0.8, linestyle="--", alpha=0.5)
    ax1.axhline(0, color="gray", linewidth=0.5)
    ax1.set_ylabel("Avg Sentiment Score", fontsize=10)
    ax1.set_title(
        f"Signal Decomposition{' — ' + ticker if ticker else ''}",
        fontsize=13, fontweight="bold",
    )
    ax1.set_ylim(-1, 1)

    # ── Panel 2: RSI with zones (if available) ──
    if has_rsi:
        ax2 = axes[1]
        ax2.plot(df[date_col], df[rsi_col], color=COLORS["accent"], linewidth=1.5, label="RSI")
        ax2.axhline(RSI_OVERBOUGHT, color=COLORS["overbought"], linewidth=1, linestyle="--",
                    label=f"Overbought ({RSI_OVERBOUGHT:.0f})")
        ax2.axhline(RSI_OVERSOLD, color=COLORS["oversold"], linewidth=1, linestyle="--",
                    label=f"Oversold ({RSI_OVERSOLD:.0f})")
        ax2.fill_between(df[date_col], RSI_OVERBOUGHT, 100,
                         alpha=0.08, color=COLORS["overbought"])
        ax2.fill_between(df[date_col], 0, RSI_OVERSOLD,
                         alpha=0.08, color=COLORS["oversold"])
        ax2.set_ylabel("RSI", fontsize=10)
        ax2.set_ylim(0, 100)
        ax2.legend(fontsize=9, loc="upper right")
        ax_return = axes[2]
    else:
        ax_return = axes[1]

    # ── Last panel: Daily returns ──
    ret_colors = [
        COLORS["positive"] if r >= 0 else COLORS["negative"]
        for r in df[return_col].fillna(0)
    ]
    ax_return.bar(df[date_col], df[return_col].fillna(0), color=ret_colors, alpha=0.75, width=1)
    ax_return.axhline(0, color="gray", linewidth=0.5)
    ax_return.set_ylabel("Daily Return (%)", fontsize=10)
    ax_return.set_xlabel("Date", fontsize=10)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
