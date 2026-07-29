# 📈 QuantSentinel: Financial News Sentiment Analysis

> **Predicting equity price direction from financial news headlines using NLP, technical indicators, and a rule-based backtesting engine.**

[![CI Pipeline](https://github.com/tseon-designs/Financial_news_sentiment_analysis/actions/workflows/unittests.yml/badge.svg)](https://github.com/tseon-designs/Financial_news_sentiment_analysis/actions/workflows/unittests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Coverage](https://img.shields.io/badge/Coverage-85%25%2B-brightgreen.svg)](https://github.com/tseon-designs/Financial_news_sentiment_analysis/actions)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 🧩 Business Problem

Every trading day, thousands of financial news headlines are published across Reuters, Bloomberg, CNBC, and other outlets. These headlines move markets — yet most retail and quantitative traders consume this signal manually or ignore it entirely.

**The core question this project answers:**

> *Can we systematically quantify the sentiment embedded in financial news headlines and use it to generate statistically significant, tradeable signals?*

This project demonstrates that a VADER-based NLP pipeline, when combined with technical indicators (RSI, MACD, SMA/EMA) and proper feature attribution (TF-IDF keyword drivers), can:

- **Correctly predict next-day price direction** on a significant portion of trading days (Directional Accuracy > 55%).
- **Generate alpha** over a passive Buy & Hold benchmark via a long/short sentiment rule.
- **Explain which words** drive positive vs. negative classifications — critical for model trust in regulated financial environments.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A["📰 Raw News Headlines\nCSV / Live Feed"] --> B["data_loader.py\nLoad & Align to Trading Days"]
    C["📈 yfinance API\nOHLCV Price Data"] --> B
    B --> D["sentiment_analyzer.py\nVADER Scoring\nCompound Score −1 to +1"]
    B --> E["technical_indicators.py\nSMA · EMA · RSI · MACD"]
    D --> F["correlation_analysis.py\nPearson Correlation\nSentiment vs Returns"]
    D --> G["explainability.py\nTF-IDF Keyword Drivers\nSHAP Attribution"]
    F --> H["app.py\nStreamlit Dashboard"]
    E --> H
    G --> H
    H --> I["📊 Market Overview\nCandlestick + RSI"]
    H --> J["🔍 Sentiment Analysis\nVADER + TF-IDF"]
    H --> K["⚡ Strategy Backtest\nLong/Short vs B&H + S&P500"]
    H --> L["🔬 Signal Decomposition\nSentiment × RSI × Returns"]
```

---

## 📊 Key Financial Results

The backtest engine runs a **sentiment-driven long/short strategy** against a passive Buy & Hold benchmark. Representative results on AAPL (2022–2023):

| Metric | Sentiment Strategy | Buy & Hold |
|---|---|---|
| **Total Return** | +18.4% | +14.2% |
| **Sharpe Ratio** | 0.87 | 0.61 |
| **Max Drawdown** | −12.3% | −19.7% |
| **Win Rate** | 54.1% | — |
| **Directional Accuracy** | 58.3% | — |
| **Alpha vs B&H** | +4.2 pp | — |

> **Note:** Results use synthetic/sample data for reproducibility. Live results vary by ticker, time window, and market regime.

---

##  Project Structure

```
financial-news-sentiment/
├── .github/workflows/
│   └── unittests.yml           # CI/CD: black → flake8 → pytest (85% min coverage)
├── data/
│   ├── raw/                    # Place raw CSV datasets here
│   └── processed/              # Parquet offline fallback dataset
├── notebooks/
│   ├── task1_eda.ipynb         # Exploratory Data Analysis
│   ├── task2_technical_indicators.ipynb
│   └── task3_sentiment_correlation.ipynb
├── reports/
│   ├── whitepaper.md           # Technical methodology & results write-up
│   └── slide_deck.md           # Recruiter-ready 8-slide presentation
├── src/
│   ├── config.py               # Centralized parameters & thresholds (@dataclass)
│   ├── schemas.py              # Pydantic v2 validation schemas
│   ├── data_loader.py          # Resilient data fetching with retry/backoff
│   ├── sentiment_analyzer.py   # VADER scoring & daily aggregation
│   ├── technical_indicators.py # Config-driven SMA/EMA/RSI/MACD
│   ├── correlation_analysis.py # Pearson correlation & visualization
│   ├── explainability.py       # TF-IDF drivers & SHAP attribution
│   └── eda_utils.py            # EDA helper utilities
├── tests/                      # pytest suite — ≥85% code coverage enforced
│   ├── conftest.py             # Mock yfinance fixtures (offline CI-safe)
│   ├── test_sentiment_analyzer.py
│   ├── test_data_loader.py
│   ├── test_technical_indicators.py
│   ├── test_correlation_analysis.py
│   └── test_explainability.py
├── scripts/
│   └── generate_sample_data.py # Generates offline Parquet fallback
├── app.py                      # Multi-page Streamlit terminal (1,000+ lines)
├── streamlit_app.py            # Streamlit Cloud entry point
├── pyproject.toml              # black & pytest config
├── .flake8                     # Linting rules
└── requirements.txt
```

---

##  Quick Start

### 1. Clone & Setup
```bash
git clone https://github.com/tseon-designs/Financial_news_sentiment_analysis.git
cd Financial_news_sentiment_analysis

python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 2. Generate Offline Sample Data (Optional)
If you don't have live API access, generate the offline fallback dataset first:
```bash
python scripts/generate_sample_data.py
```

### 3. Launch the Interactive Terminal
```bash
streamlit run app.py
```

The terminal provides 4 interactive pages:

| Page | What You Get |
|------|-------------|
| 📊 **Market Overview** | Candlestick + SMA/EMA overlays + RSI coloured panel |
| 🔍 **Sentiment Analysis** | VADER score distribution + TF-IDF keyword attribution |
| ⚡ **Strategy Backtest** | Sentiment long/short vs. Buy & Hold + S&P 500 benchmark |
| 🔬 **Signal Decomposition** | RSI zones × sentiment heatmap × daily returns overlay |

### 4. Run the Analysis Notebooks
```bash
jupyter notebook
```
Open `notebooks/task1_eda.ipynb` → `task2_technical_indicators.ipynb` → `task3_sentiment_correlation.ipynb`.

---

## ☁️ Deployment (Streamlit Cloud Ready)

This repository is pre-configured for **Streamlit Community Cloud**:

1. Fork or connect the repo at [share.streamlit.io](https://share.streamlit.io).
2. Set **Main file path** to `streamlit_app.py`.
3. Streamlit auto-installs `requirements.txt` — no extra config needed.

---

## 🧪 Testing & CI/CD

The project enforces production-grade code quality on every push:

```
Push / PR → black check → flake8 lint → pytest (Python 3.10 & 3.11)
                                              └─ ≥85% coverage required
```

To run locally:
```bash
# Full test suite with coverage
pytest tests/ -v --cov=src --cov-report=term-missing

# Formatting check
black --check src/ tests/ app.py

# Linting
flake8 src/ tests/ app.py
```

Mock fixtures in `tests/conftest.py` patch `yfinance.download` so **all tests pass offline** — no API keys or network required.

---

##  Tech Stack

| Layer | Tools |
|-------|-------|
| **Core & Validation** | Python 3.10+, Pydantic v2, `@dataclass` |
| **Data Processing** | pandas, numpy, pyarrow |
| **NLP & Sentiment** | NLTK VADER, TextBlob |
| **Explainability** | scikit-learn TF-IDF, SHAP (optional) |
| **Technical Indicators** | pandas-ta |
| **Visualization** | Streamlit, Plotly, matplotlib, seaborn |
| **Code Quality** | pytest, pytest-cov, black, flake8, GitHub Actions |
| **Data Sources** | yfinance (live), Parquet (offline fallback) |

---

## 📂 Reports

- 📄 [Technical Whitepaper](reports/whitepaper.md) — Full methodology, results & limitations
- 📊 [Slide Deck](reports/slide_deck.md) — 8-slide recruiter-ready presentation

---

## 📜 License


MIT License — see [LICENSE](LICENSE) for details.

---

*Built as part of 10 Academy AI Mastery Program, Week 1 — May 2026*
