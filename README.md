# 📈 Financial News Sentiment Analysis
### Predicting Price Moves with News Sentiment

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

## 🧭 Overview

This project is part of the **10 Academy AI Mastery Week 1 Challenge**. The goal is to build a rigorous analytical pipeline that:

1. **Quantifies sentiment** expressed in financial news headlines using NLP
2. **Computes technical indicators** from historical stock price data
3. **Measures statistical relationships** between news sentiment and stock price movements

The analysis provides actionable investment strategy recommendations by leveraging the relationship between news sentiment and daily stock returns.

---

## 🏗️ Project Structure

```
news-sentiment-analysis/
├── .github/
│   └── workflows/
│       └── unittests.yml       # CI/CD pipeline
├── data/
│   └── raw/                    # Place raw CSV datasets here
├── notebooks/
│   ├── task1_eda.ipynb         # Exploratory Data Analysis
│   ├── task2_technical_indicators.ipynb
│   └── task3_sentiment_correlation.ipynb
├── src/
│   ├── data_loader.py          # Data loading & validation
│   ├── eda_utils.py            # EDA helper functions
│   ├── sentiment_analyzer.py  # VADER sentiment analysis
│   ├── technical_indicators.py # SMA, EMA, RSI, MACD
│   └── correlation_analysis.py # Pearson correlation
├── tests/
│   ├── test_data_loader.py
│   ├── test_sentiment_analyzer.py
│   └── test_technical_indicators.py
├── scripts/
│   └── generate_sample_data.py # Generate demo data
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/news-sentiment-analysis.git
cd news-sentiment-analysis
```

### 2. Set Up Virtual Environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data
```python
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('punkt')"
```

### 5. Add Your Data
Place the FNSPID news CSV file in `data/raw/` as `news_data.csv`.

Stock data is downloaded automatically via `yfinance`.

### 6. Run the Notebooks
```bash
jupyter notebook
```

Open and run the notebooks in order:
- `notebooks/task1_eda.ipynb`
- `notebooks/task2_technical_indicators.ipynb`
- `notebooks/task3_sentiment_correlation.ipynb`

---

## 📊 Tasks Summary

### Task 1: EDA
- Descriptive statistics on headline lengths
- Publisher activity analysis
- Publication time-series trends
- Keyword & topic modeling (TF-IDF)

### Task 2: Technical Indicators
- Stock price data via yfinance
- SMA (20, 50 day), EMA (12, 26 day)
- RSI (14-period)
- MACD with signal line

### Task 3: Sentiment–Return Correlation
- VADER sentiment scoring on headlines
- Daily stock return computation
- Pearson correlation analysis
- Scatter plot + category bar chart

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Data | pandas, numpy, yfinance |
| NLP | NLTK VADER, TextBlob, scikit-learn |
| Indicators | pandas-ta |
| Visualization | matplotlib, seaborn, plotly |
| Statistics | scipy |
| Testing | pytest |
| CI/CD | GitHub Actions |

---

## 📜 License
MIT License — see [LICENSE](LICENSE) for details.

---

*Built as part of 10 Academy AI Mastery Program, Week 1 — May 2026*
