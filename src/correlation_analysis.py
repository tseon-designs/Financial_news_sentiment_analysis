"""
correlation_analysis.py
=======================
Merges daily sentiment with daily stock returns and computes
Pearson correlation. Provides visualization helpers.

Updated to import color palette from src/config.py.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import COLORS

logger = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# ── Merge & Align ──────────────────────────────────────────────────────────────

def merge_sentiment_returns(
    sentiment_df: pd.DataFrame,
    stock_df: pd.DataFrame,
    sentiment_date_col: str = "trading_date",
    stock_date_col: str = "Date",
    return_col: str = "Daily_Return",
    sentiment_col: str = "avg_sentiment",
) -> pd.DataFrame:
    """
    Merge aggregated daily sentiment with daily stock returns.

    Parameters
    ----------
    sentiment_df : pd.DataFrame
        Daily sentiment — must have [sentiment_date_col, sentiment_col].
    stock_df : pd.DataFrame
        Stock price data — must have [stock_date_col, return_col].
    sentiment_date_col : str
        Date column name in sentiment_df.
    stock_date_col : str
        Date column name in stock_df.
    return_col : str
        Return column name in stock_df.
    sentiment_col : str
        Sentiment column name in sentiment_df.

    Returns
    -------
    pd.DataFrame
        Inner-joined DataFrame with matched trading days.
        Returns an empty DataFrame (not an error) if no dates overlap.
    """
    s_df = sentiment_df.copy()
    r_df = stock_df[[stock_date_col, return_col]].copy()

    s_df[sentiment_date_col] = pd.to_datetime(s_df[sentiment_date_col])
    r_df[stock_date_col] = pd.to_datetime(r_df[stock_date_col])

    merged = pd.merge(
        s_df,
        r_df,
        left_on=sentiment_date_col,
        right_on=stock_date_col,
        how="inner",
    ).dropna(subset=[sentiment_col, return_col])

    if merged.empty:
        logger.warning(
            "merge_sentiment_returns: no overlapping dates found between "
            "sentiment and stock DataFrames. Returning empty DataFrame."
        )
    else:
        print(f"[OK] Merged dataset: {len(merged):,} matched trading days")
    return merged


# ── Correlation ────────────────────────────────────────────────────────────────

def pearson_correlation(
    df: pd.DataFrame,
    x_col: str = "avg_sentiment",
    y_col: str = "Daily_Return",
) -> Dict[str, object]:
    """
    Calculate Pearson correlation coefficient and p-value.

    Parameters
    ----------
    df : pd.DataFrame
        Merged DataFrame containing both sentiment and return columns.
    x_col : str
        Independent variable column (sentiment score).
    y_col : str
        Dependent variable column (daily return).

    Returns
    -------
    Dict with keys: corr, p_value, n, strength, direction,
                    significant, interpretation.

    Raises
    ------
    ValueError
        If fewer than 2 complete observations remain after dropping NaN.
    """
    clean = df[[x_col, y_col]].dropna()

    if len(clean) < 2:
        raise ValueError(
            f"pearson_correlation requires at least 2 complete observations; "
            f"got {len(clean)} after dropping NaN."
        )

    corr, p_val = stats.pearsonr(clean[x_col], clean[y_col])

    if abs(corr) >= 0.5:
        strength = "strong"
    elif abs(corr) >= 0.3:
        strength = "moderate"
    elif abs(corr) >= 0.1:
        strength = "weak"
    else:
        strength = "negligible"

    direction = "positive" if corr > 0 else "negative"
    sig = (
        "statistically significant (p < 0.05)"
        if p_val < 0.05
        else "not statistically significant (p ≥ 0.05)"
    )

    result: Dict[str, object] = {
        "corr": round(corr, 4),
        "p_value": round(p_val, 6),
        "n": len(clean),
        "strength": strength,
        "direction": direction,
        "significant": bool(p_val < 0.05),
        "interpretation": (
            f"r = {corr:.4f} — {strength} {direction} correlation; {sig}."
        ),
    }
    print(f"\n📊 Pearson Correlation Results:")
    print(f"   r = {result['corr']}  |  p-value = {result['p_value']}")
    print(f"   n = {result['n']} trading days")
    print(f"   → {result['interpretation']}")
    return result


# ── Visualisations ─────────────────────────────────────────────────────────────

def plot_scatter_correlation(
    df: pd.DataFrame,
    x_col: str = "avg_sentiment",
    y_col: str = "Daily_Return",
    corr_result: Optional[Dict[str, object]] = None,
    ticker: str = "",
    save_path: Optional[str] = None,
) -> None:
    """
    Scatter plot of sentiment vs. daily returns with regression line
    and correlation annotation.
    """
    clean = df[[x_col, y_col]].dropna()
    corr_val = (
        corr_result["corr"]
        if corr_result
        else stats.pearsonr(clean[x_col], clean[y_col])[0]
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = [
        COLORS["positive"] if r >= 0 else COLORS["negative"]
        for r in clean[y_col]
    ]
    ax.scatter(clean[x_col], clean[y_col], c=colors, alpha=0.6, s=40, edgecolors="none")

    m, b = np.polyfit(clean[x_col], clean[y_col], 1)
    x_line = np.linspace(clean[x_col].min(), clean[x_col].max(), 200)
    ax.plot(
        x_line, m * x_line + b,
        color=COLORS["dark"], linewidth=2, linestyle="--", label="Trend line",
    )

    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.axvline(0, color="gray", linewidth=0.8, linestyle=":")

    ax.annotate(
        f"r = {corr_val:.4f}",
        xy=(0.05, 0.92), xycoords="axes fraction",
        fontsize=13, fontweight="bold",
        color=COLORS["dark"],
        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray", alpha=0.8),
    )

    ax.set_xlabel("Average Daily Sentiment Score (VADER Compound)", fontsize=12)
    ax.set_ylabel("Daily Stock Return (%)", fontsize=12)
    title = "News Sentiment vs. Daily Stock Return"
    if ticker:
        title += f" — {ticker}"
    ax.set_title(title, fontsize=14, fontweight="bold")

    pos_patch = mpatches.Patch(color=COLORS["positive"], label="Positive return day")
    neg_patch = mpatches.Patch(color=COLORS["negative"], label="Negative return day")
    ax.legend(handles=[pos_patch, neg_patch], loc="lower right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_avg_return_by_sentiment_category(
    df: pd.DataFrame,
    sentiment_label_col: str = "sentiment_label",
    return_col: str = "Daily_Return",
    ticker: str = "",
    save_path: Optional[str] = None,
) -> None:
    """
    Bar chart: Average daily return per sentiment category
    (Positive / Neutral / Negative).
    """
    category_order = ["Positive", "Neutral", "Negative"]
    avg_returns = (
        df.groupby(sentiment_label_col)[return_col]
        .mean()
        .reindex(category_order)
        .dropna()
    )

    bar_colors = [
        COLORS.get(cat.lower(), COLORS["primary"]) for cat in avg_returns.index
    ]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(
        avg_returns.index,
        avg_returns.values,
        color=bar_colors,
        edgecolor="white",
        linewidth=1.2,
        width=0.5,
    )

    for bar, val in zip(bars, avg_returns.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.03 if val >= 0 else -0.06),
            f"{val:.3f}%",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Sentiment Category", fontsize=12)
    ax.set_ylabel("Average Daily Return (%)", fontsize=12)
    title = "Average Daily Stock Return by Sentiment Category"
    if ticker:
        title += f" — {ticker}"
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_sentiment_vs_price_timeline(
    merged_df: pd.DataFrame,
    date_col: str = "trading_date",
    sentiment_col: str = "avg_sentiment",
    return_col: str = "Daily_Return",
    ticker: str = "",
    save_path: Optional[str] = None,
) -> None:
    """
    Dual-axis time-series: sentiment (bar) overlaid with daily return (line).
    """
    df = merged_df.copy().sort_values(date_col)

    fig, ax1 = plt.subplots(figsize=(14, 6))

    bar_colors = [
        COLORS["positive"] if v >= 0.05 else COLORS["negative"] if v <= -0.05
        else COLORS["neutral"]
        for v in df[sentiment_col]
    ]
    ax1.bar(df[date_col], df[sentiment_col], color=bar_colors, alpha=0.6, label="Sentiment")
    ax1.set_ylabel("Avg Sentiment Score", fontsize=11, color=COLORS["dark"])
    ax1.tick_params(axis="y", labelcolor=COLORS["dark"])
    ax1.set_xlabel("Date", fontsize=11)

    ax2 = ax1.twinx()
    ax2.plot(
        df[date_col], df[return_col],
        color=COLORS["primary"], linewidth=1.5, alpha=0.8, label="Daily Return",
    )
    ax2.set_ylabel("Daily Return (%)", fontsize=11, color=COLORS["primary"])
    ax2.tick_params(axis="y", labelcolor=COLORS["primary"])

    title = "Sentiment Score vs. Daily Return Over Time"
    if ticker:
        title += f" — {ticker}"
    ax1.set_title(title, fontsize=13, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
