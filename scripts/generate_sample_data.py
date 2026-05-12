"""
generate_sample_data.py
=======================
Generates synthetic financial news + stock price data for testing
when the real FNSPID dataset is not available.

Usage:
    python scripts/generate_sample_data.py
"""

import os
import sys
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ── Config ─────────────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
N_ARTICLES = 5000
TICKERS = ["AAPL", "TSLA", "AMZN", "GOOGL", "MSFT"]
START_DATE = datetime(2019, 1, 1)
END_DATE = datetime(2023, 12, 31)
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── Headline Templates ──────────────────────────────────────────────────────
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
    "editor@seekingalpha.com", "news@benzinga.com", "tips@reuters.com",
]


def random_headline(ticker: str) -> tuple:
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
    rand_hour = random.choice(
        [7, 8, 9, 9, 9, 10, 10, 10, 11, 12, 13, 14, 15, 16, 17, 20]
    )
    rand_min = random.randint(0, 59)
    return start + timedelta(days=rand_days, hours=rand_hour, minutes=rand_min)


def generate_news_data(n: int = N_ARTICLES) -> pd.DataFrame:
    rows = []
    for _ in range(n):
        ticker = random.choice(TICKERS)
        headline, _ = random_headline(ticker)
        pub_date = random_date(START_DATE, END_DATE)
        publisher = random.choice(PUBLISHERS)
        rows.append({
            "headline": headline,
            "url": f"https://example.com/news/{ticker.lower()}-{pub_date.strftime('%Y%m%d')}",
            "publisher": publisher,
            "date": pub_date.strftime("%Y-%m-%d %H:%M:%S-04:00"),
            "stock": ticker,
        })
    return pd.DataFrame(rows)


def generate_stock_data(ticker: str, n_days: int = 1200) -> pd.DataFrame:
    dates = pd.bdate_range(start=START_DATE, periods=n_days)
    price = 150.0
    prices = []
    for _ in dates:
        change = np.random.normal(0.0003, 0.015)
        price *= (1 + change)
        prices.append(price)

    df = pd.DataFrame({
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
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Generate news data
    print("Generating synthetic news data ...")
    news_df = generate_news_data(N_ARTICLES)
    news_path = os.path.join(OUTPUT_DIR, "news_data.csv")
    news_df.to_csv(news_path, index=False)
    print(f"   [OK] Saved {len(news_df):,} articles -> {news_path}")

    # Generate stock data for each ticker
    for ticker in TICKERS:
        print(f"Generating stock data for {ticker} ...")
        stock_df = generate_stock_data(ticker)
        stock_path = os.path.join(OUTPUT_DIR, f"{ticker}_stock.csv")
        stock_df.to_csv(stock_path, index=False)
        print(f"   [OK] Saved {len(stock_df):,} rows -> {stock_path}")

    print("\nSample data generation complete!")
    print(f"   Files saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("\nNext step: Open notebooks/ and run the notebooks in order.")


if __name__ == "__main__":
    main()
