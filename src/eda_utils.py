"""
eda_utils.py
============
Helper functions for Exploratory Data Analysis on the news dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from collections import Counter
import re

# Optional imports
try:
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False

try:
    from wordcloud import WordCloud
    _WORDCLOUD_AVAILABLE = True
except ImportError:
    _WORDCLOUD_AVAILABLE = False

# ── Style ──────────────────────────────────────────────────────────────────
PALETTE = "viridis"
plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})


# ── Text Utilities ─────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Lowercase, remove punctuation and extra whitespace."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_top_keywords(texts: pd.Series, n: int = 20,
                         ngram_range: tuple = (1, 2)) -> pd.DataFrame:
    """
    Extract top N keywords/phrases using TF-IDF.

    Parameters
    ----------
    texts : pd.Series of str
    n : int — Number of top terms to return
    ngram_range : tuple — (1,1) = unigrams, (1,2) = unigrams + bigrams

    Returns
    -------
    pd.DataFrame with columns [term, tfidf_score]
    """
    if not _SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn not installed. Run: pip install scikit-learn")

    cleaned = texts.apply(clean_text)
    tfidf = TfidfVectorizer(
        max_features=500,
        stop_words="english",
        ngram_range=ngram_range
    )
    matrix = tfidf.fit_transform(cleaned)
    scores = matrix.sum(axis=0).A1
    terms = tfidf.get_feature_names_out()
    top_idx = scores.argsort()[::-1][:n]
    return pd.DataFrame({"term": terms[top_idx], "tfidf_score": scores[top_idx]})


# ── Descriptive Stats ──────────────────────────────────────────────────────

def headline_length_stats(df: pd.DataFrame, col: str = "headline_length") -> pd.Series:
    """Return descriptive statistics for headline lengths."""
    return df[col].describe().round(2)


def publisher_counts(df: pd.DataFrame, top_n: int = 15) -> pd.Series:
    """Return top N publishers by article count."""
    return df["publisher"].value_counts().head(top_n)


def articles_per_day(df: pd.DataFrame, date_col: str = "date_only") -> pd.Series:
    """Return article count per day."""
    return df.groupby(date_col).size().sort_index()


# ── Visualizations ─────────────────────────────────────────────────────────

def plot_headline_length_dist(df: pd.DataFrame, col: str = "headline_length",
                               save_path: str = None):
    """Plot distribution of headline lengths."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df[col].dropna(), bins=50, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.axvline(df[col].mean(), color="crimson", linestyle="--", linewidth=1.5,
               label=f"Mean: {df[col].mean():.0f}")
    ax.axvline(df[col].median(), color="orange", linestyle="--", linewidth=1.5,
               label=f"Median: {df[col].median():.0f}")
    ax.set_xlabel("Headline Length (characters)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Distribution of Headline Lengths", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_top_publishers(df: pd.DataFrame, top_n: int = 15, save_path: str = None):
    """Horizontal bar chart of top publishers by article count."""
    counts = publisher_counts(df, top_n=top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(counts.index[::-1], counts.values[::-1],
                   color=sns.color_palette(PALETTE, len(counts)))
    ax.set_xlabel("Number of Articles", fontsize=12)
    ax.set_title(f"Top {top_n} Most Active Publishers", fontsize=14, fontweight="bold")
    for bar, val in zip(bars, counts.values[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:,}", va="center", fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_articles_over_time(df: pd.DataFrame, freq: str = "W", save_path: str = None):
    """Time-series of article publication frequency."""
    df = df.copy()
    df["date_ts"] = pd.to_datetime(df["date_only"])
    ts = df.set_index("date_ts").resample(freq).size()
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.fill_between(ts.index, ts.values, alpha=0.3, color="#4C72B0")
    ax.plot(ts.index, ts.values, color="#4C72B0", linewidth=1.5)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Number of Articles", fontsize=12)
    label = "Weekly" if freq == "W" else "Daily"
    ax.set_title(f"{label} Article Publication Frequency", fontsize=14, fontweight="bold")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=45)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_publication_hour(df: pd.DataFrame, save_path: str = None):
    """Bar chart of articles by hour of day."""
    fig, ax = plt.subplots(figsize=(12, 5))
    hour_counts = df["hour"].value_counts().sort_index()
    colors = ["#e74c3c" if (8 <= h <= 16) else "#4C72B0" for h in hour_counts.index]
    ax.bar(hour_counts.index, hour_counts.values, color=colors, edgecolor="white")
    ax.set_xlabel("Hour of Day (UTC-4)", fontsize=12)
    ax.set_ylabel("Number of Articles", fontsize=12)
    ax.set_title("Article Publication by Hour of Day", fontsize=14, fontweight="bold")
    ax.set_xticks(range(0, 24))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_top_keywords(df_keywords: pd.DataFrame, top_n: int = 20, save_path: str = None):
    """Horizontal bar chart of top TF-IDF keywords."""
    data = df_keywords.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(data["term"][::-1], data["tfidf_score"][::-1],
                   color=sns.color_palette("coolwarm", len(data)))
    ax.set_xlabel("TF-IDF Score", fontsize=12)
    ax.set_title(f"Top {top_n} Keywords in Financial Headlines", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_wordcloud(texts: pd.Series, save_path: str = None):
    """Generate a word cloud from headline texts."""
    if not _WORDCLOUD_AVAILABLE:
        print("⚠️  wordcloud not installed. Run: pip install wordcloud")
        return
    cleaned = " ".join(texts.apply(clean_text).tolist())
    wc = WordCloud(
        width=1200, height=600,
        background_color="white",
        colormap="viridis",
        max_words=200,
        stopwords=None
    ).generate(cleaned)
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Word Cloud — Financial News Headlines", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
