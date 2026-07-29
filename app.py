"""
app.py
======
QuantSentinel — Interactive Financial Sentiment Terminal
A multi-page Streamlit application for quantitative finance analysis.

Pages
-----
1. Market Overview    — Candlestick chart + SMA/EMA + RSI panel
2. Sentiment Analysis — VADER scores, distribution, TF-IDF drivers
3. Strategy Backtest  — Sentiment-driven long/short vs. Buy & Hold
4. Signal Decomposition — RSI zones + sentiment heatmap overlay

Caching Strategy
----------------
  @st.cache_data(ttl=3600) on all yfinance fetches and heavy NLP computations.
  Falls back to data/processed/sample_news_prices.parquet if live APIs fail.

Streamlit Cloud Ready
---------------------
  Entry point: streamlit_app.py at repo root (imports and calls main() from here).
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

# ── Project root on path ───────────────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import (
    DEFAULT_APP_CONFIG,
    DEFAULT_INDICATOR_PARAMS,
    DEFAULT_SENTIMENT_THRESHOLDS,
    COLORS,
    SAMPLE_PARQUET,
    SentimentThresholds,
)
from src.data_loader import MarketClosureError, load_stock_data
from src.sentiment_analyzer import classify_sentiment, score_headlines_vader
from src.technical_indicators import compute_all_indicators, compute_rsi

logger = logging.getLogger(__name__)

_CFG = DEFAULT_APP_CONFIG

# ── Streamlit Page Config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title=_CFG.page_title,
    page_icon=_CFG.page_icon,
    layout=_CFG.layout,
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #1a1f2e 50%, #0d1420 100%);
    }
    .metric-card {
        background: linear-gradient(135deg, #1e2535 0%, #252d40 100%);
        border: 1px solid rgba(52, 152, 219, 0.2);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin: 0.3rem 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(52, 152, 219, 0.15);
    }
    .metric-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #8892a4;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
        color: #e8eaf0;
    }
    .metric-value.positive { color: #2ecc71; }
    .metric-value.negative { color: #e74c3c; }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #3498db;
        border-bottom: 2px solid rgba(52, 152, 219, 0.3);
        padding-bottom: 0.4rem;
        margin-bottom: 1rem;
    }
    .pill-badge {
        display: inline-block;
        padding: 0.2rem 0.7rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .pill-positive { background: rgba(46,204,113,0.15); color: #2ecc71; border: 1px solid rgba(46,204,113,0.3); }
    .pill-negative { background: rgba(231,76,60,0.15); color: #e74c3c; border: 1px solid rgba(231,76,60,0.3); }
    .pill-neutral  { background: rgba(149,165,166,0.15); color: #bdc3c7; border: 1px solid rgba(149,165,166,0.3); }
    .stAlert { border-radius: 10px; }
    div[data-testid="stSidebarContent"] {
        background: linear-gradient(180deg, #141922 0%, #1a2030 100%);
        border-right: 1px solid rgba(52,152,219,0.15);
    }
    .stButton > button {
        background: linear-gradient(135deg, #2980b9, #3498db);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        letter-spacing: 0.03em;
        padding: 0.5rem 1.5rem;
        transition: all 0.2s ease;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #3498db, #5dade2);
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(52,152,219,0.4);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# Cached Data Loaders
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=_CFG.cache_ttl_seconds, show_spinner=False)
def cached_load_stock(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download stock data with 1-hour cache and automatic fallback.

    Falls back to the sample Parquet dataset if yfinance fails
    (rate limit, network outage, invalid ticker).
    """
    try:
        return load_stock_data(ticker, start=start, end=end)
    except (MarketClosureError, Exception) as exc:
        logger.warning("Live fetch failed for %s: %s — trying Parquet fallback.", ticker, exc)
        return _load_parquet_fallback(ticker)


@st.cache_data(ttl=_CFG.cache_ttl_seconds, show_spinner=False)
def cached_load_news(ticker: str) -> pd.DataFrame:
    """
    Load sample headlines for a given ticker from the offline Parquet dataset.
    """
    return _load_parquet_fallback(ticker, data_type="news")


@st.cache_data(ttl=_CFG.cache_ttl_seconds, show_spinner=False)
def cached_score_headlines(df: pd.DataFrame, thresholds_tuple: Tuple) -> pd.DataFrame:
    """Score headlines with VADER (cached — avoids re-running on every rerender)."""
    thresholds = SentimentThresholds(
        pos_threshold=thresholds_tuple[0],
        neg_threshold=thresholds_tuple[1],
    )
    return score_headlines_vader(df, thresholds=thresholds)


def _load_parquet_fallback(
    ticker: str, data_type: str = "price"
) -> pd.DataFrame:
    """
    Load offline sample data from the bundled Parquet file.

    Parameters
    ----------
    ticker : str
        Ticker to filter from the sample dataset.
    data_type : str
        'price' or 'news'

    Returns
    -------
    pd.DataFrame
        Filtered sample DataFrame (empty if ticker not found or file missing).
    """
    if not SAMPLE_PARQUET.exists():
        st.warning(
            "[WARN] Live API unavailable and no offline fallback found. "
            "Run `python scripts/generate_sample_data.py` to create sample data."
        )
        return pd.DataFrame()

    try:
        df = pd.read_parquet(SAMPLE_PARQUET)
        if data_type == "price" and "Date" in df.columns:
            return df[df.get("ticker", pd.Series()) == ticker] if "ticker" in df.columns else df
        elif data_type == "news" and "headline" in df.columns:
            if "stock" in df.columns:
                filtered = df[df["stock"] == ticker]
                return filtered if not filtered.empty else df
        return df
    except Exception as e:
        logger.error("Failed to load Parquet fallback: %s", e)
        return pd.DataFrame()


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> Dict:
    """Render sidebar controls and return user selections."""
    with st.sidebar:
        st.markdown(
            "## 📈 QuantSentinel\n"
            "*Financial Sentiment Terminal*"
        )
        st.markdown("---")

        st.markdown("### 🎯 Market Parameters")
        ticker = st.text_input(
            "Stock Ticker",
            value=_CFG.default_ticker,
            max_chars=10,
            help="Enter a valid ticker symbol (e.g. AAPL, TSLA, MSFT)",
            key="sidebar_ticker",
        ).upper().strip()

        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", value=pd.to_datetime(_CFG.default_start))
        with col2:
            end_date = st.date_input("End Date", value=pd.to_datetime(_CFG.default_end))

        st.markdown("---")
        st.markdown("### 🧭 Navigation")
        page = st.radio(
            "Select Page",
            ["📊 Market Overview", "🔍 Sentiment Analysis",
             "⚡ Strategy Backtest", "🔬 Signal Decomposition"],
            key="nav_page",
        )

        st.markdown("---")
        st.markdown(
            "**Source:** [GitHub](https://github.com/tseon-designs/Financial_news_sentiment_analysis)  \n"
            "**Stack:** `VADER · yfinance · Streamlit · Plotly`",
            unsafe_allow_html=False,
        )

    return {
        "ticker": ticker,
        "start": str(start_date),
        "end": str(end_date),
        "page": page,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Shared Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _metric_card(label: str, value: str, css_class: str = "") -> str:
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value {css_class}">{value}</div>'
        f"</div>"
    )


def _color_for(val: float) -> str:
    return COLORS["positive"] if val >= 0 else COLORS["negative"]


def _plotly_dark_layout(title: str = "", **kwargs) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=15, color="#e8eaf0"), x=0.02),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(20,25,38,0.8)",
        font=dict(family="Inter", color="#c8d0de", size=12),
        xaxis=dict(
            showgrid=True, gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.1)",
        ),
        yaxis=dict(
            showgrid=True, gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.1)",
        ),
        margin=dict(l=20, r=20, t=60, b=20),
        **kwargs,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Page 1 — Market Overview
# ══════════════════════════════════════════════════════════════════════════════

def page_market_overview(ticker: str, start: str, end: str) -> None:
    st.markdown(f"## 📊 Market Overview — `{ticker}`")

    with st.spinner(f"Loading market data for {ticker}…"):
        df = cached_load_stock(ticker, start, end)

    if df.empty:
        st.error("No market data available. Check the ticker and date range.")
        return

    # Ensure Daily_Return exists (Parquet fallback may not include it)
    if "Daily_Return" not in df.columns:
        if "Adj Close" in df.columns:
            df["Daily_Return"] = df["Adj Close"].pct_change() * 100
        else:
            df["Daily_Return"] = float("nan")

    df = compute_all_indicators(df)

    # ── KPI Row ──
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else df.iloc[-1]
    price_change = latest["Adj Close"] - prev["Adj Close"]
    pct_change = (price_change / prev["Adj Close"]) * 100

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        css = "positive" if price_change >= 0 else "negative"
        st.markdown(_metric_card("Last Price", f"${latest['Adj Close']:.2f}", css), unsafe_allow_html=True)
    with k2:
        css = "positive" if pct_change >= 0 else "negative"
        sign = "▲" if pct_change >= 0 else "▼"
        st.markdown(_metric_card("Day Change", f"{sign} {abs(pct_change):.2f}%", css), unsafe_allow_html=True)
    with k3:
        rsi_val = latest.get("RSI_14", float("nan"))
        rsi_str = f"{rsi_val:.1f}" if not np.isnan(rsi_val) else "N/A"
        rsi_css = "negative" if rsi_val > 70 else "positive" if rsi_val < 30 else ""
        st.markdown(_metric_card("RSI (14)", rsi_str, rsi_css), unsafe_allow_html=True)
    with k4:
        vol = latest.get("Volume", 0)
        st.markdown(_metric_card("Volume", f"{int(vol / 1e6):.1f}M"), unsafe_allow_html=True)
    with k5:
        n_days = len(df)
        st.markdown(_metric_card("Trading Days", f"{n_days:,}"), unsafe_allow_html=True)

    st.markdown("")

    # ── Candlestick + Moving Averages ──
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.7, 0.3],
    )

    fig.add_trace(
        go.Candlestick(
            x=df["Date"], open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Adj Close"],
            name="OHLC",
            increasing_line_color=COLORS["positive"],
            decreasing_line_color=COLORS["negative"],
            increasing_fillcolor=COLORS["positive"],
            decreasing_fillcolor=COLORS["negative"],
        ),
        row=1, col=1,
    )

    if "SMA_20" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["Date"], y=df["SMA_20"], name="SMA 20",
                       line=dict(color="#f39c12", width=1.5, dash="solid")),
            row=1, col=1,
        )
    if "SMA_50" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["Date"], y=df["SMA_50"], name="SMA 50",
                       line=dict(color="#9b59b6", width=1.5, dash="dot")),
            row=1, col=1,
        )

    # ── RSI Panel ──
    if "RSI_14" in df.columns:
        rsi_colors = [
            COLORS["negative"] if v > 70 else COLORS["positive"] if v < 30
            else COLORS["primary"]
            for v in df["RSI_14"].fillna(50)
        ]
        fig.add_trace(
            go.Bar(x=df["Date"], y=df["RSI_14"], name="RSI (14)",
                   marker_color=rsi_colors, opacity=0.8),
            row=2, col=1,
        )
        fig.add_hline(y=70, line_color=COLORS["negative"], line_dash="dash",
                      line_width=1, row=2, col=1, annotation_text="OB 70",
                      annotation_font_color=COLORS["negative"])
        fig.add_hline(y=30, line_color=COLORS["positive"], line_dash="dash",
                      line_width=1, row=2, col=1, annotation_text="OS 30",
                      annotation_font_color=COLORS["positive"])

    fig.update_layout(
        **_plotly_dark_layout(f"{ticker} Price Chart with Technical Indicators"),
        xaxis_rangeslider_visible=False,
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01,
            xanchor="right", x=1,
            font=dict(size=11),
        ),
        height=600,
    )
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="RSI", row=2, col=1, range=[0, 100])

    st.plotly_chart(fig, use_container_width=True)

    # ── Raw Data Expander ──
    with st.expander("📋 Raw Price Data"):
        display_price_cols = [c for c in ["Date", "Open", "High", "Low", "Adj Close", "Volume", "Daily_Return"] if c in df.columns]
        fmt = {k: v for k, v in {
            "Open": "${:.2f}", "High": "${:.2f}", "Low": "${:.2f}",
            "Adj Close": "${:.2f}", "Daily_Return": "{:.2f}%",
            "Volume": "{:,.0f}",
        }.items() if k in display_price_cols}
        st.dataframe(
            df[display_price_cols].tail(50).style.format(fmt),
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# Page 2 — Sentiment Analysis
# ══════════════════════════════════════════════════════════════════════════════

def page_sentiment_analysis(ticker: str) -> None:
    st.markdown(f"## 🔍 Sentiment Analysis — `{ticker}`")

    news_df = cached_load_news(ticker)

    if news_df.empty or "headline" not in news_df.columns:
        st.warning(
            "No headline data found for this ticker in the sample dataset. "
            "The offline dataset includes: AAPL, TSLA, AMZN, GOOGL, MSFT."
        )
        return

    # Filter to ticker if possible
    if "stock" in news_df.columns:
        ticker_news = news_df[news_df["stock"] == ticker].copy()
        if ticker_news.empty:
            ticker_news = news_df.copy()
    else:
        ticker_news = news_df.copy()

    with st.spinner("Scoring headlines with VADER…"):
        scored = cached_score_headlines(
            ticker_news[["headline"] + (["stock"] if "stock" in ticker_news.columns else [])],
            thresholds_tuple=(
                DEFAULT_SENTIMENT_THRESHOLDS.pos_threshold,
                DEFAULT_SENTIMENT_THRESHOLDS.neg_threshold,
            ),
        )

    # ── KPIs ──
    label_counts = scored["sentiment_label"].value_counts()
    pos_pct = label_counts.get("Positive", 0) / len(scored) * 100
    neg_pct = label_counts.get("Negative", 0) / len(scored) * 100
    neu_pct = label_counts.get("Neutral", 0) / len(scored) * 100
    mean_score = scored["sentiment_compound"].mean()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(_metric_card("Headlines Analysed", f"{len(scored):,}"), unsafe_allow_html=True)
    with k2:
        css = "positive" if mean_score >= 0 else "negative"
        st.markdown(_metric_card("Mean Sentiment", f"{mean_score:.4f}", css), unsafe_allow_html=True)
    with k3:
        st.markdown(_metric_card("Positive %", f"{pos_pct:.1f}%", "positive"), unsafe_allow_html=True)
    with k4:
        st.markdown(_metric_card("Negative %", f"{neg_pct:.1f}%", "negative"), unsafe_allow_html=True)

    st.markdown("")

    col_left, col_right = st.columns([1, 1])

    # ── Donut Chart ──
    with col_left:
        st.markdown('<div class="section-header">Sentiment Distribution</div>', unsafe_allow_html=True)
        donut_colors = [COLORS["positive"], COLORS["neutral"], COLORS["negative"]]
        labels_order = ["Positive", "Neutral", "Negative"]
        values_order = [label_counts.get(l, 0) for l in labels_order]

        fig_donut = go.Figure(go.Pie(
            labels=labels_order,
            values=values_order,
            hole=0.6,
            marker=dict(colors=donut_colors, line=dict(color="#1a1f2e", width=3)),
            textinfo="percent+label",
            textfont=dict(size=13),
        ))
        fig_donut.update_layout(
            **_plotly_dark_layout(),
            showlegend=False,
            height=320,
            annotations=[dict(
                text=f"{mean_score:.3f}",
                x=0.5, y=0.5, font_size=22, font_color="#e8eaf0",
                showarrow=False,
                font=dict(family="JetBrains Mono"),
            )],
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    # ── Compound Score Distribution ──
    with col_right:
        st.markdown('<div class="section-header">Score Distribution</div>', unsafe_allow_html=True)
        fig_hist = go.Figure(go.Histogram(
            x=scored["sentiment_compound"],
            nbinsx=40,
            marker=dict(
                color=scored["sentiment_compound"].apply(
                    lambda x: COLORS["positive"] if x >= 0.05
                    else COLORS["negative"] if x <= -0.05 else COLORS["neutral"]
                ),
                line=dict(width=0.5, color="#1a1f2e"),
            ),
        ))
        fig_hist.add_vline(x=0, line_dash="dash", line_color="gray", line_width=1)
        fig_hist.add_vline(x=0.05, line_dash="dot", line_color=COLORS["positive"],
                           annotation_text="+threshold", line_width=1)
        fig_hist.add_vline(x=-0.05, line_dash="dot", line_color=COLORS["negative"],
                           annotation_text="−threshold", line_width=1)
        fig_hist.update_layout(
            **_plotly_dark_layout("VADER Compound Score Distribution"),
            xaxis_title="Compound Score",
            yaxis_title="Frequency",
            height=320,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # ── TF-IDF Keyword Drivers ──
    st.markdown('<div class="section-header">TF-IDF Sentiment Drivers</div>', unsafe_allow_html=True)
    try:
        from src.explainability import extract_tfidf_drivers, plot_feature_importance
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        drivers = extract_tfidf_drivers(
            scored["headline"], scored["sentiment_label"], n_top=12
        )

        if not drivers.empty:
            classes = sorted(drivers["sentiment_class"].unique())
            cols = st.columns(len(classes))
            class_colors_map = {
                "Positive": COLORS["positive"],
                "Negative": COLORS["negative"],
                "Neutral": COLORS["neutral"],
            }
            for col, cls in zip(cols, classes):
                with col:
                    subset = (
                        drivers[drivers["sentiment_class"] == cls]
                        .nlargest(10, "tfidf_score")
                        .sort_values("tfidf_score")
                    )
                    fig_bar = go.Figure(go.Bar(
                        x=subset["tfidf_score"],
                        y=subset["term"],
                        orientation="h",
                        marker=dict(
                            color=class_colors_map.get(cls, COLORS["primary"]),
                            opacity=0.85,
                        ),
                    ))
                    fig_bar.update_layout(
                        **_plotly_dark_layout(f"{cls} Keywords"),
                        height=350,
                        margin=dict(l=10, r=10, t=50, b=10),
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)
    except Exception as e:
        st.info(f"TF-IDF drivers unavailable: {e}")

    # ── Headlines Table ──
    with st.expander("📰 Sample Headlines with VADER Scores"):
        display_cols = ["headline", "sentiment_compound", "sentiment_label"]
        if "stock" in scored.columns:
            display_cols = ["stock"] + display_cols

        _styler = scored[display_cols].head(50).style.format(
            {"sentiment_compound": "{:.4f}"}
        )
        # pandas >= 2.1 renamed Styler.applymap -> Styler.map
        _style_fn = lambda v: (
            f"color: {COLORS['positive']}" if v == "Positive"
            else f"color: {COLORS['negative']}" if v == "Negative" else ""
        )
        _apply_method = getattr(_styler, "map", None) or getattr(_styler, "applymap")
        _styler = _apply_method(_style_fn, subset=["sentiment_label"])
        st.dataframe(_styler, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# Page 3 — Strategy Backtest
# ══════════════════════════════════════════════════════════════════════════════

def page_strategy_backtest(ticker: str, start: str, end: str) -> None:
    st.markdown(f"## ⚡ Strategy Backtest — `{ticker}`")
    st.markdown(
        "Simulate a **long/short sentiment-driven strategy** and compare it against "
        "a passive Buy & Hold benchmark. Adjust thresholds below and click **Run Backtest**."
    )

    # ── Controls inside a Form (prevents reruns on slider drag) ──
    with st.form("backtest_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            pos_thresh = st.slider(
                "🟢 Long Signal Threshold",
                min_value=0.00, max_value=0.50,
                value=float(DEFAULT_SENTIMENT_THRESHOLDS.pos_threshold),
                step=0.01, format="%.2f",
                help="Sentiment score above this → BUY (long position)",
            )
        with col2:
            neg_thresh = st.slider(
                "🔴 Short Signal Threshold",
                min_value=-0.50, max_value=0.00,
                value=float(DEFAULT_SENTIMENT_THRESHOLDS.neg_threshold),
                step=0.01, format="%.2f",
                help="Sentiment score below this → SELL/SHORT",
            )
        with col3:
            initial_capital = st.number_input(
                "💰 Initial Capital (USD)",
                min_value=1_000, max_value=10_000_000,
                value=10_000, step=1_000,
            )

        submitted = st.form_submit_button("🚀 Run Backtest", use_container_width=True)

    if not submitted:
        st.info("👆 Set your parameters and click **Run Backtest** to begin.")
        return

    if pos_thresh <= neg_thresh:
        st.error("Long threshold must be greater than Short threshold.")
        return

    with st.spinner("Running backtest…"):
        stock_df = cached_load_stock(ticker, start, end)
        news_df = cached_load_news(ticker)

    if stock_df.empty:
        st.error("No price data available.")
        return

    # Generate signals from sample sentiment data
    if not news_df.empty and "headline" in news_df.columns:
        if "stock" in news_df.columns:
            news_ticker = news_df[news_df["stock"] == ticker].copy()
            if news_ticker.empty:
                news_ticker = news_df.copy()
        else:
            news_ticker = news_df.copy()

        thresholds = SentimentThresholds(
            pos_threshold=pos_thresh,
            neg_threshold=neg_thresh,
        )
        scored = cached_score_headlines(
            news_ticker[["headline"]],
            thresholds_tuple=(pos_thresh, neg_thresh),
        )

        if "trading_date" in news_ticker.columns:
            scored["trading_date"] = news_ticker["trading_date"].values
        else:
            # Assign evenly spaced trading dates from stock data
            trading_dates = stock_df["Date"].values
            n_scored = len(scored)
            scored["trading_date"] = np.resize(trading_dates, n_scored)

        daily_sentiment = (
            scored.groupby("trading_date")["sentiment_compound"]
            .mean()
            .reset_index()
            .rename(columns={"sentiment_compound": "avg_sentiment"})
        )
        daily_sentiment["trading_date"] = pd.to_datetime(daily_sentiment["trading_date"])

        # Ensure Daily_Return exists (Parquet fallback may not include it)
        if "Daily_Return" not in stock_df.columns:
            if "Adj Close" in stock_df.columns:
                stock_df["Daily_Return"] = stock_df["Adj Close"].pct_change() * 100
            else:
                stock_df["Daily_Return"] = float("nan")

        merged = pd.merge(
            stock_df[["Date", "Daily_Return"]],
            daily_sentiment,
            left_on="Date",
            right_on="trading_date",
            how="left",
        )
        merged["avg_sentiment"] = merged["avg_sentiment"].fillna(0)
    else:
        # No news data → use random walk as proxy; guard Daily_Return
        np.random.seed(42)
        if "Daily_Return" not in stock_df.columns:
            if "Adj Close" in stock_df.columns:
                stock_df["Daily_Return"] = stock_df["Adj Close"].pct_change() * 100
            else:
                stock_df["Daily_Return"] = float("nan")
        merged = stock_df[["Date", "Daily_Return"]].copy()
        merged["avg_sentiment"] = np.random.uniform(-0.3, 0.3, len(merged))

    # ── Signal Generation ──
    merged["signal"] = merged["avg_sentiment"].apply(
        lambda s: 1 if s >= pos_thresh else (-1 if s <= neg_thresh else 0)
    )
    merged["strategy_return"] = merged["signal"].shift(1).fillna(0) * merged["Daily_Return"].fillna(0)
    merged["bh_return"] = merged["Daily_Return"].fillna(0)

    # ── Cumulative Returns ──
    merged["cum_strategy"] = (1 + merged["strategy_return"] / 100).cumprod() * initial_capital
    merged["cum_bh"] = (1 + merged["bh_return"] / 100).cumprod() * initial_capital

    # ── Performance Metrics ──
    def _sharpe(returns: pd.Series, rf: float = 0.0) -> float:
        daily_rf = rf / 252
        excess = returns / 100 - daily_rf
        return (excess.mean() / excess.std() * np.sqrt(252)) if excess.std() > 0 else 0.0

    def _max_drawdown(cum_values: pd.Series) -> float:
        rolling_max = cum_values.cummax()
        drawdown = (cum_values - rolling_max) / rolling_max
        return drawdown.min() * 100

    def _win_rate(returns: pd.Series) -> float:
        non_zero = returns[returns != 0]
        return (non_zero > 0).mean() * 100 if len(non_zero) > 0 else 0.0

    def _directional_accuracy(signals: pd.Series, returns: pd.Series) -> float:
        """Percentage of active signal days where direction prediction is correct."""
        active = signals.shift(1).fillna(0) != 0
        if active.sum() == 0:
            return 0.0
        correct = (np.sign(signals.shift(1).fillna(0)) == np.sign(returns.fillna(0))) & active
        return correct.sum() / active.sum() * 100

    strat_sharpe = _sharpe(merged["strategy_return"])
    bh_sharpe = _sharpe(merged["bh_return"])
    strat_dd = _max_drawdown(merged["cum_strategy"])
    bh_dd = _max_drawdown(merged["cum_bh"])
    strat_wr = _win_rate(merged["strategy_return"])
    strat_dra = _directional_accuracy(merged["signal"], merged["Daily_Return"])

    final_strat = merged["cum_strategy"].iloc[-1]
    final_bh = merged["cum_bh"].iloc[-1]
    strat_total_return = (final_strat / initial_capital - 1) * 100
    bh_total_return = (final_bh / initial_capital - 1) * 100
    alpha = strat_total_return - bh_total_return

    # ── KPI Row (6 metrics) ──
    st.markdown("### 📊 Performance Metrics")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        css = "positive" if strat_total_return >= 0 else "negative"
        st.markdown(_metric_card("Strategy Return", f"{strat_total_return:.1f}%", css), unsafe_allow_html=True)
    with k2:
        css = "positive" if alpha >= 0 else "negative"
        st.markdown(_metric_card("Alpha vs B&H", f"{alpha:+.1f}%", css), unsafe_allow_html=True)
    with k3:
        css = "positive" if strat_sharpe >= 1 else "negative" if strat_sharpe < 0 else ""
        st.markdown(_metric_card("Sharpe Ratio", f"{strat_sharpe:.2f}", css), unsafe_allow_html=True)
    with k4:
        st.markdown(_metric_card("Max Drawdown", f"{strat_dd:.1f}%", "negative"), unsafe_allow_html=True)
    with k5:
        css = "positive" if strat_wr >= 50 else "negative"
        st.markdown(_metric_card("Win Rate", f"{strat_wr:.1f}%", css), unsafe_allow_html=True)
    with k6:
        css = "positive" if strat_dra >= 55 else "negative" if strat_dra < 50 else ""
        st.markdown(_metric_card("Directional Acc.", f"{strat_dra:.1f}%", css), unsafe_allow_html=True)

    st.markdown("")

    # ── S&P 500 Benchmark ──
    sp500_cum: Optional[pd.Series] = None
    sp500_total_return: Optional[float] = None
    sp500_sharpe: Optional[float] = None
    sp500_dd: Optional[float] = None
    try:
        with st.spinner("Fetching S&P 500 benchmark…"):
            sp500_raw = cached_load_stock("^GSPC", start, end)
        if not sp500_raw.empty and "Daily_Return" in sp500_raw.columns:
            sp500_returns = sp500_raw["Daily_Return"].fillna(0)
            sp500_cum_raw = (1 + sp500_returns / 100).cumprod() * initial_capital
            # Align to merged dates
            sp500_aligned = pd.DataFrame(
                {"Date": sp500_raw["Date"], "cum_sp500": sp500_cum_raw}
            )
            merged_sp = pd.merge(
                merged[["Date"]], sp500_aligned, on="Date", how="left"
            )
            sp500_cum = merged_sp["cum_sp500"].ffill()
            if sp500_cum is not None and not sp500_cum.dropna().empty:
                final_sp500 = sp500_cum.dropna().iloc[-1]
                sp500_total_return = (final_sp500 / initial_capital - 1) * 100
                sp500_sharpe = _sharpe(sp500_returns)
                sp500_dd = _max_drawdown(sp500_cum.fillna(initial_capital))
    except Exception as _sp_err:
        logger.info("S&P 500 fetch skipped: %s", _sp_err)

    # ── Cumulative Return Chart ──
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=merged["Date"], y=merged["cum_strategy"],
        name="Sentiment Strategy",
        line=dict(color=COLORS["primary"], width=2.5),
    ))
    fig.add_trace(go.Scatter(
        x=merged["Date"], y=merged["cum_bh"],
        name="Buy & Hold",
        line=dict(color=COLORS["neutral"], width=1.8, dash="dash"),
    ))
    if sp500_cum is not None and not sp500_cum.dropna().empty:
        fig.add_trace(go.Scatter(
            x=merged["Date"], y=sp500_cum,
            name="S&P 500",
            line=dict(color=COLORS["warning"], width=1.5, dash="dot"),
        ))
    fig.add_hline(
        y=initial_capital, line_dash="dot", line_color="gray",
        line_width=1, annotation_text="Initial Capital",
    )
    fig.update_layout(
        **_plotly_dark_layout("Cumulative Portfolio Value"),
        yaxis_title="Portfolio Value (USD)",
        xaxis_title="Date",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        yaxis=dict(tickprefix="$"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Signal Distribution ──
    with st.expander("📋 Signal Distribution & Stats"):
        signal_counts = merged["signal"].value_counts().rename(
            {1: "Long (Buy)", -1: "Short (Sell)", 0: "Hold (Neutral)"}
        )
        st.bar_chart(signal_counts)

        st.markdown("#### Detailed Metrics Comparison")
        sp500_col = {
            "S&P 500 (^GSPC)": [
                f"{sp500_total_return:.2f}%" if sp500_total_return is not None else "N/A",
                f"{sp500_sharpe:.3f}" if sp500_sharpe is not None else "N/A",
                f"{sp500_dd:.2f}%" if sp500_dd is not None else "N/A",
                "N/A",
                "N/A",
            ]
        }
        comparison = pd.DataFrame(
            {
                "Metric": [
                    "Total Return",
                    "Sharpe Ratio",
                    "Max Drawdown",
                    "Win Rate",
                    "Directional Accuracy",
                ],
                "Sentiment Strategy": [
                    f"{strat_total_return:.2f}%",
                    f"{strat_sharpe:.3f}",
                    f"{strat_dd:.2f}%",
                    f"{strat_wr:.1f}%",
                    f"{strat_dra:.1f}%",
                ],
                "Buy & Hold": [
                    f"{bh_total_return:.2f}%",
                    f"{bh_sharpe:.3f}",
                    f"{bh_dd:.2f}%",
                    "N/A",
                    "N/A",
                ],
                **sp500_col,
            }
        )
        st.dataframe(comparison, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# Page 4 — Signal Decomposition
# ══════════════════════════════════════════════════════════════════════════════

def page_signal_decomposition(ticker: str, start: str, end: str) -> None:
    st.markdown(f"## 🔬 Signal Decomposition — `{ticker}`")
    st.markdown(
        "Visual breakdown of how **sentiment scores** interact with "
        "**RSI overbought/oversold boundaries** and **daily returns**."
    )

    with st.spinner("Loading data…"):
        stock_df = cached_load_stock(ticker, start, end)
        news_df = cached_load_news(ticker)

    if stock_df.empty:
        st.error("No price data available.")
        return

    stock_with_rsi = compute_rsi(stock_df)

    if not news_df.empty and "headline" in news_df.columns:
        if "stock" in news_df.columns:
            news_ticker = news_df[news_df["stock"] == ticker].copy()
            if news_ticker.empty:
                news_ticker = news_df.copy()
        else:
            news_ticker = news_df.copy()

        scored = cached_score_headlines(
            news_ticker[["headline"]],
            thresholds_tuple=(
                DEFAULT_SENTIMENT_THRESHOLDS.pos_threshold,
                DEFAULT_SENTIMENT_THRESHOLDS.neg_threshold,
            ),
        )

        trading_dates = stock_df["Date"].values
        n_scored = len(scored)
        scored["trading_date"] = pd.to_datetime(np.resize(trading_dates, n_scored))

        daily_sentiment = (
            scored.groupby("trading_date")["sentiment_compound"]
            .mean()
            .reset_index()
            .rename(columns={"sentiment_compound": "avg_sentiment"})
        )
        daily_sentiment["trading_date"] = pd.to_datetime(daily_sentiment["trading_date"])

        # Ensure Daily_Return exists in stock_with_rsi (Parquet fallback may not include it)
        if "Daily_Return" not in stock_with_rsi.columns:
            if "Adj Close" in stock_with_rsi.columns:
                stock_with_rsi["Daily_Return"] = stock_with_rsi["Adj Close"].pct_change() * 100
            else:
                stock_with_rsi["Daily_Return"] = float("nan")

        rsi_merge_cols = [c for c in ["Date", "Daily_Return", "RSI_14"] if c in stock_with_rsi.columns]
        merged = pd.merge(
            stock_with_rsi[rsi_merge_cols],
            daily_sentiment,
            left_on="Date",
            right_on="trading_date",
            how="left",
        )
        merged["avg_sentiment"] = merged["avg_sentiment"].fillna(0)
    else:
        np.random.seed(42)
        # Ensure Daily_Return exists (Parquet fallback may not include it)
        if "Daily_Return" not in stock_with_rsi.columns:
            if "Adj Close" in stock_with_rsi.columns:
                stock_with_rsi["Daily_Return"] = stock_with_rsi["Adj Close"].pct_change() * 100
            else:
                stock_with_rsi["Daily_Return"] = float("nan")
        fallback_cols = [c for c in ["Date", "Daily_Return", "RSI_14"] if c in stock_with_rsi.columns]
        merged = stock_with_rsi[fallback_cols].copy()
        merged["avg_sentiment"] = np.random.uniform(-0.3, 0.3, len(merged))

    # ── 3-Panel Plotly Decomposition ──
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.35, 0.35, 0.30],
        subplot_titles=["Sentiment Heatmap", "RSI (14)", "Daily Returns (%)"],
    )

    # Panel 1: Sentiment bars
    sent_colors = [
        COLORS["positive"] if v >= 0.05 else COLORS["negative"] if v <= -0.05
        else COLORS["neutral"]
        for v in merged["avg_sentiment"].fillna(0)
    ]
    fig.add_trace(
        go.Bar(x=merged["Date"], y=merged["avg_sentiment"].fillna(0),
               name="Sentiment", marker_color=sent_colors, opacity=0.85),
        row=1, col=1,
    )
    fig.add_hline(y=0.05, line_color=COLORS["positive"], line_dash="dot",
                  line_width=0.8, row=1, col=1)
    fig.add_hline(y=-0.05, line_color=COLORS["negative"], line_dash="dot",
                  line_width=0.8, row=1, col=1)

    # Panel 2: RSI with zones
    if "RSI_14" in merged.columns:
        rsi_series = merged["RSI_14"].fillna(50)
        rsi_colors = [
            COLORS["negative"] if v > 70 else COLORS["positive"] if v < 30
            else COLORS["accent"]
            for v in rsi_series
        ]
        fig.add_trace(
            go.Scatter(x=merged["Date"], y=rsi_series, name="RSI",
                       line=dict(color=COLORS["accent"], width=1.8)),
            row=2, col=1,
        )
        fig.add_hrect(y0=70, y1=100, fillcolor=COLORS["negative"],
                      opacity=0.06, line_width=0, row=2, col=1)
        fig.add_hrect(y0=0, y1=30, fillcolor=COLORS["positive"],
                      opacity=0.06, line_width=0, row=2, col=1)
        fig.add_hline(y=70, line_color=COLORS["negative"], line_dash="dash",
                      line_width=1, row=2, col=1)
        fig.add_hline(y=30, line_color=COLORS["positive"], line_dash="dash",
                      line_width=1, row=2, col=1)

    # Panel 3: Daily returns
    ret_colors = [
        COLORS["positive"] if r >= 0 else COLORS["negative"]
        for r in merged["Daily_Return"].fillna(0)
    ]
    fig.add_trace(
        go.Bar(x=merged["Date"], y=merged["Daily_Return"].fillna(0),
               name="Daily Return", marker_color=ret_colors, opacity=0.8),
        row=3, col=1,
    )

    fig.update_layout(
        **_plotly_dark_layout(f"Signal Decomposition — {ticker}"),
        height=700,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Sentiment", row=1, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    fig.update_yaxes(title_text="Return (%)", row=3, col=1)

    st.plotly_chart(fig, use_container_width=True)

    # ── Word Attribution ──
    st.markdown('<div class="section-header">🔤 Single Headline Attribution</div>', unsafe_allow_html=True)
    headline_input = st.text_input(
        "Enter a financial headline to decompose:",
        value="Apple beats earnings expectations, stock soars to all-time high",
        key="explain_input",
    )
    if headline_input.strip():
        try:
            from src.explainability import explain_single_headline

            word_scores = explain_single_headline(headline_input, n_words=15)
            if word_scores:
                words = list(word_scores.keys())
                scores = list(word_scores.values())
                bar_colors = [
                    COLORS["positive"] if s > 0 else COLORS["negative"] if s < 0
                    else COLORS["neutral"]
                    for s in scores
                ]
                fig_words = go.Figure(go.Bar(
                    x=scores,
                    y=words,
                    orientation="h",
                    marker_color=bar_colors,
                    opacity=0.85,
                ))
                fig_words.add_vline(x=0, line_color="gray", line_dash="dash", line_width=1)
                fig_words.update_layout(
                    **_plotly_dark_layout("Word-Level Sentiment Attribution (VADER)"),
                    xaxis_title="VADER Compound Score",
                    height=350,
                )
                st.plotly_chart(fig_words, use_container_width=True)
            else:
                st.info("No sentiment-bearing words found in this headline.")
        except Exception as e:
            st.warning(f"Attribution unavailable: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# Main Router
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Main application entry point."""
    controls = render_sidebar()
    ticker = controls["ticker"] or _CFG.default_ticker
    start = controls["start"]
    end = controls["end"]
    page = controls["page"]

    if "Market Overview" in page:
        page_market_overview(ticker, start, end)
    elif "Sentiment Analysis" in page:
        page_sentiment_analysis(ticker)
    elif "Strategy Backtest" in page:
        page_strategy_backtest(ticker, start, end)
    elif "Signal Decomposition" in page:
        page_signal_decomposition(ticker, start, end)


if __name__ == "__main__":
    main()
