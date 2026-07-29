"""
generate_sample_data.py
=======================
Generates synthetic financial news + stock price data for testing
when the real FNSPID dataset is not available.

Updated to generate both:
  1. Individual CSVs (for the legacy notebook workflow)
  2. A bundled Parquet dataset (`sample_news_prices.parquet`) for the Streamlit app offline fallback.

Usage:
    python scripts/generate_sample_data.py
"""

from __future__ import annotations

import os
import sys
import random
from datetime import datetime, timedelta
import logging

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import DEFAULT_SAMPLE_CONFIG, RAW_DATA_DIR, SAMPLE_PARQUET

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# ── Headline Templates ────────────────────────────────────────────────────────
POSITIVE_HEADLINES = [
    "{ticker} crushes quarterly earnings expectations",
    "{ticker} stock soars after record revenue announcement",
    "{ticker} raises guidance, analysts upgrade to buy",
    "{ticker} announces major partnership deal",
    "Investors cheer as {ticker} beats Wall Street estimates",
    "{ticker} surges to 52-week high on strong outlook",
    "{ticker} CEO announces groundbreaking new product",
    "Strong demand drives {ticker} to record profits",
    "{ticker} dividend increase signals confidence in growth",
    "{ticker} acquires rival in landmark deal",
]

NEGATIVE_HEADLINES = [
    "{ticker} misses earnings expectations, stock tumbles",
    "{ticker} faces regulatory scrutiny over data practices",
    "{ticker} recalls major product line amid safety concerns",
    "Analysts downgrade {ticker} citing slowing growth",
    "{ticker} stock hits 52-week low after disappointing guidance",
    "{ticker} CEO resigns amid accounting probe",
    "{ticker} loses major contract, shares drop sharply",
    "Supply chain woes continue to pressure {ticker} margins",
    "{ticker} faces class-action lawsuit from investors",
    "{ticker} cuts jobs as restructuring continues",
]

NEUTRAL_HEADLINES = [
    "{ticker} reports earnings in line with expectations",
    "{ticker} announces board meeting scheduled for next month",
    "Analysts maintain hold rating on {ticker}",
    "{ticker} files quarterly report with SEC",
    "{ticker} CFO to present at investor conference",
    "Markets flat as {ticker} awaits Fed decision impact",
    "{ticker} completes share buyback program",
    "{ticker} opens new regional office",
    "{ticker} updates privacy policy for users",
    "Institutional investors increase {ticker} holdings slightly",
]

PUBLISHERS = [
    "Reuters", "Bloomberg", "CNBC", "MarketWatch", "TheStreet",
    "Benzinga", "InvestorPlace", "Motley Fool", "Seeking Alpha",
    "Yahoo Finance", "Barron's", "Financial Times",
]


def random_headline(ticker: str) -> tuple[str, str]:
    """Return (headline, sentiment_type) for a given ticker."""
    roll = random.random()
    if roll < 0.45:
        return random.choice(POSITIVE_HEADLINES).format(ticker=ticker), "positive"
    elif roll < 0.70:
        return random.choice(NEGATIVE_HEADLINES).format(ticker=ticker), "negative"
    else:
        return random.choice(NEUTRAL_HEADLINES).format(ticker=ticker), "neutral"


def random_date(start: datetime, end: datetime) -> datetime:
    delta = end - start
    rand_days = random.randint(0, delta.days)
    rand_hour = random.choice([7, 8, 9, 9, 9, 10, 10, 10, 11, 12, 13, 14, 15, 16, 17, 20])
    rand_min = random.randint(0, 59)
    return start + timedelta(days=rand_days, hours=rand_hour, minutes=rand_min)


def generate_news_data(cfg=DEFAULT_SAMPLE_CONFIG) -> pd.DataFrame:
    rows = []
    start_dt = pd.to_datetime(cfg.start_date)
    end_dt = pd.to_datetime(cfg.end_date)
    
    for _ in range(cfg.n_articles):
        ticker = random.choice(cfg.tickers)
        headline, _ = random_headline(ticker)
        pub_date = random_date(start_dt, end_dt)
        publisher = random.choice(PUBLISHERS)
        rows.append({
            "headline": headline,
            "url": f"https://example.com/news/{ticker.lower()}-{pub_date.strftime('%Y%m%d')}",
            "publisher": publisher,
            "date": pub_date.strftime("%Y-%m-%d %H:%M:%S-04:00"),
            "stock": ticker,
        })
    return pd.DataFrame(rows)


def generate_stock_data(ticker: str, cfg=DEFAULT_SAMPLE_CONFIG) -> pd.DataFrame:
    dates = pd.bdate_range(start=cfg.start_date, periods=cfg.n_stock_days)
    price = cfg.initial_price
    prices = []
    
    for _ in dates:
        change = np.random.normal(cfg.daily_drift, cfg.daily_volatility)
        price *= (1 + change)
        prices.append(price)

    df = pd.DataFrame({
        "ticker": ticker,
        "Date": dates,
        "Open": [p * np.random.uniform(0.99, 1.01) for p in prices],
        "High": [p * np.random.uniform(1.00, 1.03) for p in prices],
        "Low": [p * np.random.uniform(0.97, 1.00) for p in prices],
        "Close": prices,
        "Adj Close": [p * 0.99 for p in prices],
        "Volume": [int(np.random.uniform(10_000_000, 100_000_000)) for _ in prices],
    })
    return df


def main():
    cfg = DEFAULT_SAMPLE_CONFIG
    random.seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)

    # Ensure output directories exist
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(SAMPLE_PARQUET.parent, exist_ok=True)

    # 1. Generate News Data
    logger.info("Generating synthetic news data...")
    news_df = generate_news_data(cfg)
    
    # Save to CSV for legacy notebooks
    news_csv_path = RAW_DATA_DIR / "news_data.csv"
    news_df.to_csv(news_csv_path, index=False)
    logger.info(f"  [OK] Saved {len(news_df):,} articles -> {news_csv_path}")

    # 2. Generate Stock Data
    stock_dfs = []
    for ticker in cfg.tickers:
        logger.info(f"Generating stock data for {ticker}...")
        stock_df = generate_stock_data(ticker, cfg)
        stock_dfs.append(stock_df)
        
        # Save individual CSVs for legacy notebooks
        stock_csv_path = RAW_DATA_DIR / f"{ticker}_stock.csv"
        stock_df.drop(columns=["ticker"]).to_csv(stock_csv_path, index=False)
        logger.info(f"  [OK] Saved {len(stock_df):,} rows -> {stock_csv_path}")

    # 3. Create Unified Parquet Fallback
    logger.info("\nCreating unified Parquet fallback dataset for Streamlit app...")
    combined_stock_df = pd.concat(stock_dfs, ignore_index=True)
    
    try:
        # Pre-process news dates to align with stock 'Date' format loosely for the fallback
        news_df['date'] = pd.to_datetime(news_df['date'], utc=True)
        
        # We save a unified parquet file with a multi-index or distinct tables using pyarrow,
        # but pandas `to_parquet` doesn't natively support multiple dataframes in one file easily without pyarrow datasets.
        # So we'll save them as two separate parquet files in the same directory, or a single combined df if we melt/merge.
        # Actually, let's keep them in one file by doing an outer join or just concatenating with a 'record_type' column.
        
        news_df["record_type"] = "news"
        combined_stock_df["record_type"] = "price"
        
        fallback_df = pd.concat([news_df, combined_stock_df], ignore_index=True)
        fallback_df.to_parquet(SAMPLE_PARQUET, index=False)
        
        logger.info(f"  [OK] Saved fallback dataset -> {SAMPLE_PARQUET}")
    except Exception as e:
        logger.error(f"  [FAIL] Failed to save Parquet fallback: {e}")

    logger.info("\nSample data generation complete!")
    logger.info("Next steps:")
    logger.info("  1. Run `streamlit run app.py` to test the terminal offline mode.")
    logger.info("  2. Run `jupyter notebook` to explore the notebooks.")

if __name__ == "__main__":
    main()
