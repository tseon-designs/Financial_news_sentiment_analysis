"""
correlation_analysis.py
=======================
Merges daily sentiment with daily stock returns and computes
Pearson correlation. Provides visualization helpers.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ─────────────────────────────────────────────
# Merge & Align
# ─────────────────────────────────────────────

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
    sentiment_date_col, stock_date_col, return_col, sentiment_col : str

    Returns
    -------
    pd.DataFrame with matched rows (inner join on date).
    """
    s_df = sentiment_df.copy()
    r_df = stock_df[[stock_date_col, return_col]].copy()

    s_df[sentiment_date_col] = pd.to_datetime(s_df[sentiment_date_col])
    r_df[stock_date_col] = pd.to_datetime(r_df[stock_date_col])

    merged = pd.merge(
        s_df, r_df,
        left_on=sentiment_date_col,
        right_on=stock_date_col,
        how="inner"
    ).dropna(subset=[sentiment_col, return_col])

    print(f"✅ Merged dataset: {len(merged):,} matched trading days")
    return merged


# ─────────────────────────────────────────────
# Correlation
# ─────────────────────────────────────────────

def pearson_correlation(
    df: pd.DataFrame,
    x_col: str = "avg_sentiment",
    y_col: str = "Daily_Return"
) -> dict:
    """
    Calculate Pearson correlation coefficient and p-value.

    Returns
    -------
    dict with keys: corr, p_value, n, interpretation
    """
    clean = df[[x_col, y_col]].dropna()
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
    sig = "statistically significant (p < 0.05)" if p_val < 0.05 else "not statistically significant (p ≥ 0.05)"

    result = {
        "corr": round(corr, 4),
        "p_value": round(p_val, 6),
        "n": len(clean),
        "strength": strength,
        "direction": direction,
        "significant": p_val < 0.05,
        "interpretation": (
            f"r = {corr:.4f} — {strength} {direction} correlation; {sig}."
        )
    }
    print(f"\n📊 Pearson Correlation Results:")
    print(f"   r = {result['corr']}  |  p-value = {result['p_value']}")
    print(f"   n = {result['n']} trading days")
    print(f"   → {result['interpretation']}")
    return result


# ─────────────────────────────────────────────
# Visualizations
# ─────────────────────────────────────────────

def plot_scatter_correlation(
    df: pd.DataFrame,
    x_col: str = "avg_sentiment",
    y_col: str = "Daily_Return",
    corr_result: dict = None,
    ticker: str = "",
    save_path: str = None
):
    """
    Scatter plot of sentiment vs. daily returns with regression line
    and correlation annotation.
    """
    clean = df[[x_col, y_col]].dropna()
    corr_val = corr_result["corr"] if corr_result else stats.pearsonr(clean[x_col], clean[y_col])[0]

    fig, ax = plt.subplots(figsize=(10, 7))

    # Color by return sign
    colors = ["#2ecc71" if r >= 0 else "#e74c3c" for r in clean[y_col]]
    ax.scatter(clean[x_col], clean[y_col], c=colors, alpha=0.6, s=40, edgecolors="none")

    # Regression line
    m, b = np.polyfit(clean[x_col], clean[y_col], 1)
    x_line = np.linspace(clean[x_col].min(), clean[x_col].max(), 200)
    ax.plot(x_line, m * x_line + b, color="#2c3e50", linewidth=2, linestyle="--", label="Trend line")

    # Zero lines
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.axvline(0, color="gray", linewidth=0.8, linestyle=":")

    # Annotation
    ax.annotate(
        f"r = {corr_val:.4f}",
        xy=(0.05, 0.92), xycoords="axes fraction",
        fontsize=13, fontweight="bold",
        color="#2c3e50",
        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray", alpha=0.8)
    )

    ax.set_xlabel("Average Daily Sentiment Score (VADER Compound)", fontsize=12)
    ax.set_ylabel("Daily Stock Return (%)", fontsize=12)
    title = f"News Sentiment vs. Daily Stock Return"
    if ticker:
        title += f" — {ticker}"
    ax.set_title(title, fontsize=14, fontweight="bold")

    pos_patch = mpatches.Patch(color="#2ecc71", label="Positive return day")
    neg_patch = mpatches.Patch(color="#e74c3c", label="Negative return day")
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
    save_path: str = None
):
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

    colors = {
        "Positive": "#2ecc71",
        "Neutral": "#95a5a6",
        "Negative": "#e74c3c"
    }
    bar_colors = [colors.get(c, "#4C72B0") for c in avg_returns.index]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(avg_returns.index, avg_returns.values, color=bar_colors,
                  edgecolor="white", linewidth=1.2, width=0.5)

    for bar, val in zip(bars, avg_returns.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.03 if val >= 0 else -0.06),
            f"{val:.3f}%",
            ha="center", va="bottom", fontsize=11, fontweight="bold"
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
    save_path: str = None
):
    """
    Dual-axis time-series: sentiment (bar) overlaid with daily return (line).
    """
    df = merged_df.copy().sort_values(date_col)

    fig, ax1 = plt.subplots(figsize=(14, 6))

    # Bar: sentiment
    bar_colors = ["#2ecc71" if v >= 0.05 else "#e74c3c" if v <= -0.05
                  else "#bdc3c7" for v in df[sentiment_col]]
    ax1.bar(df[date_col], df[sentiment_col], color=bar_colors, alpha=0.6, label="Sentiment")
    ax1.set_ylabel("Avg Sentiment Score", fontsize=11, color="#2c3e50")
    ax1.tick_params(axis="y", labelcolor="#2c3e50")
    ax1.set_xlabel("Date", fontsize=11)

    # Line: return
    ax2 = ax1.twinx()
    ax2.plot(df[date_col], df[return_col], color="#3498db", linewidth=1.5, alpha=0.8, label="Daily Return")
    ax2.set_ylabel("Daily Return (%)", fontsize=11, color="#3498db")
    ax2.tick_params(axis="y", labelcolor="#3498db")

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
