"""
eda_utils.py
============
Exploratory Data Analysis helper utilities for the Financial News
Sentiment Analysis pipeline.

Provides quick summary and plotting helpers used in the EDA notebooks
(task1_eda.ipynb) and ad-hoc analysis sessions.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── DataFrame Inspection ───────────────────────────────────────────────────────


def df_summary(df: pd.DataFrame) -> Dict[str, object]:
    """
    Return a concise summary dictionary for a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to summarise.

    Returns
    -------
    Dict[str, object]
        Keys: shape, dtypes (dict), null_counts (dict), numeric_stats (dict).
    """
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "null_counts": df.isnull().sum().to_dict(),
        "numeric_stats": df.describe().to_dict() if not df.select_dtypes(include="number").empty else {},
    }


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a missing-value report for all columns in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Columns: column, missing_count, missing_pct, dtype.
        Sorted descending by missing_pct.
    """
    total = len(df)
    missing = df.isnull().sum()
    report = pd.DataFrame(
        {
            "column": missing.index,
            "missing_count": missing.values,
            "missing_pct": (missing.values / total * 100).round(2),
            "dtype": df.dtypes.astype(str).values,
        }
    )
    return report[report["missing_count"] > 0].sort_values("missing_pct", ascending=False).reset_index(drop=True)


# ── Headline Analysis ──────────────────────────────────────────────────────────


def headline_length_stats(
    df: pd.DataFrame, text_col: str = "headline"
) -> pd.DataFrame:
    """
    Compute word count and character count statistics for headlines.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing a text column.
    text_col : str
        Name of the column containing headline strings.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with added 'word_count' and 'char_count' columns.
    """
    if text_col not in df.columns:
        raise KeyError(f"Column '{text_col}' not found. Available: {list(df.columns)}")
    out = df.copy()
    out["word_count"] = out[text_col].fillna("").str.split().str.len()
    out["char_count"] = out[text_col].fillna("").str.len()
    return out


def top_publishers(
    df: pd.DataFrame,
    publisher_col: str = "publisher",
    n: int = 10,
) -> pd.Series:
    """
    Return the top-N publishers by article count.

    Parameters
    ----------
    df : pd.DataFrame
    publisher_col : str
    n : int

    Returns
    -------
    pd.Series
        Index = publisher name, values = article count.
    """
    if publisher_col not in df.columns:
        raise KeyError(f"Column '{publisher_col}' not found.")
    return df[publisher_col].value_counts().head(n)


def articles_per_ticker(
    df: pd.DataFrame,
    stock_col: str = "stock",
) -> pd.Series:
    """Return article counts grouped by ticker symbol."""
    if stock_col not in df.columns:
        raise KeyError(f"Column '{stock_col}' not found.")
    return df[stock_col].value_counts()


# ── Time Series Helpers ────────────────────────────────────────────────────────


def articles_over_time(
    df: pd.DataFrame,
    date_col: str = "date",
    freq: str = "W",
) -> pd.Series:
    """
    Count articles published per time period.

    Parameters
    ----------
    df : pd.DataFrame
    date_col : str
        Column containing publication datetime.
    freq : str
        Pandas offset alias (e.g. 'D' daily, 'W' weekly, 'M' monthly).

    Returns
    -------
    pd.Series
        Datetime-indexed article counts.
    """
    if date_col not in df.columns:
        raise KeyError(f"Column '{date_col}' not found.")
    ts = pd.to_datetime(df[date_col])
    return ts.dt.to_period(freq).value_counts().sort_index()


# ── Quick Plots ────────────────────────────────────────────────────────────────


def plot_sentiment_distribution(
    df: pd.DataFrame,
    label_col: str = "sentiment_label",
    title: str = "Sentiment Distribution",
    colors: Optional[Dict[str, str]] = None,
    save_path: Optional[str] = None,
) -> None:
    """
    Bar chart of sentiment label counts.

    Parameters
    ----------
    df : pd.DataFrame
    label_col : str
        Column containing 'Positive', 'Negative', 'Neutral' labels.
    title : str
    colors : Dict[str, str], optional
        Mapping from label to hex color.
    save_path : str, optional
        If provided, saves the figure to this path.
    """
    if label_col not in df.columns:
        raise KeyError(f"Column '{label_col}' not found.")

    default_colors = {
        "Positive": "#2ecc71",
        "Negative": "#e74c3c",
        "Neutral": "#95a5a6",
    }
    colors = colors or default_colors
    counts = df[label_col].value_counts()
    bar_colors = [colors.get(lbl, "#3498db") for lbl in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.index, counts.values, color=bar_colors, alpha=0.85, edgecolor="none")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Sentiment Label", fontsize=11)
    ax.set_ylabel("Article Count", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, (lbl, cnt) in enumerate(zip(counts.index, counts.values)):
        ax.text(i, cnt + max(counts) * 0.01, f"{cnt:,}", ha="center", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_price_with_volume(
    df: pd.DataFrame,
    date_col: str = "Date",
    price_col: str = "Close",
    volume_col: str = "Volume",
    ticker: str = "",
    save_path: Optional[str] = None,
) -> None:
    """
    Dual-panel price + volume chart for a stock DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
    date_col : str
    price_col : str
    volume_col : str
    ticker : str
    save_path : str, optional
    """
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True,
    )

    ax1.plot(df[date_col], df[price_col], color="#3498db", linewidth=1.5)
    ax1.set_title(
        f"Price & Volume{' — ' + ticker if ticker else ''}",
        fontsize=13, fontweight="bold",
    )
    ax1.set_ylabel("Close Price (USD)", fontsize=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    if volume_col in df.columns:
        ax2.bar(df[date_col], df[volume_col] / 1e6, color="#9b59b6", alpha=0.7, width=1)
        ax2.set_ylabel("Volume (M)", fontsize=10)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

    ax2.set_xlabel("Date", fontsize=10)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
