"""
test_explainability.py
======================
Unit tests for src/explainability.py

Covers:
  - extract_tfidf_drivers: correct columns, row count, class filtering
  - explain_single_headline: returns dict of {word: float}
  - compute_shap_values: graceful None return when SHAP unavailable
  - plot_feature_importance: runs without error on valid input
  - plot_signal_decomposition: runs without error on synthetic data
"""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.explainability import (
    compute_shap_values,
    explain_single_headline,
    extract_tfidf_drivers,
    plot_feature_importance,
    plot_signal_decomposition,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def labelled_headlines():
    """20 headlines with known sentiment labels for TF-IDF tests."""
    headlines = pd.Series(
        [
            "Apple crushes earnings, stock soars",
            "Tesla beats revenue expectations by wide margin",
            "Amazon partnership boosts shares to record",
            "Google announces record profits this quarter",
            "Microsoft dividend signals strong growth outlook",
            "Tesla recall causes massive safety concerns",
            "Company misses earnings, shares drop sharply",
            "Regulatory probe hammers stock amid scandal",
            "CEO resigns after accounting fraud discovered",
            "Supply chain crisis crushes profit margins severely",
            "Federal Reserve holds rates steady as expected",
            "Markets flat ahead of central bank meeting",
            "Quarterly report filed with SEC on schedule",
            "Board meeting scheduled for next month review",
            "Analysts maintain neutral hold rating today",
            "Apple stock surges on amazing new product launch",
            "Investors celebrate blowout quarterly earnings beat",
            "Revenue misses forecasts, guidance cut sharply",
            "Stock tumbles on unexpected CEO departure announcement",
            "Earnings in line with analyst estimates this quarter",
        ]
    )
    labels = pd.Series(
        ["Positive"] * 5
        + ["Negative"] * 5
        + ["Neutral"] * 5
        + ["Positive"] * 2
        + ["Negative"] * 2
        + ["Neutral"] * 1
    )
    return headlines, labels


# ── Tests: extract_tfidf_drivers ──────────────────────────────────────────────

class TestExtractTfidfDrivers:
    def test_returns_dataframe(self, labelled_headlines):
        headlines, labels = labelled_headlines
        result = extract_tfidf_drivers(headlines, labels, n_top=5)
        assert isinstance(result, pd.DataFrame)

    def test_expected_columns(self, labelled_headlines):
        headlines, labels = labelled_headlines
        result = extract_tfidf_drivers(headlines, labels, n_top=5)
        for col in ["term", "tfidf_score", "sentiment_class"]:
            assert col in result.columns

    def test_correct_classes_present(self, labelled_headlines):
        headlines, labels = labelled_headlines
        result = extract_tfidf_drivers(headlines, labels, n_top=5)
        classes = set(result["sentiment_class"].unique())
        assert {"Positive", "Negative", "Neutral"} == classes

    def test_n_top_respected(self, labelled_headlines):
        headlines, labels = labelled_headlines
        n = 3
        result = extract_tfidf_drivers(headlines, labels, n_top=n)
        for cls in result["sentiment_class"].unique():
            count = (result["sentiment_class"] == cls).sum()
            assert count <= n, f"Expected ≤{n} terms for {cls}, got {count}"

    def test_tfidf_scores_non_negative(self, labelled_headlines):
        headlines, labels = labelled_headlines
        result = extract_tfidf_drivers(headlines, labels, n_top=10)
        assert (result["tfidf_score"] >= 0).all()

    def test_raises_on_length_mismatch(self):
        with pytest.raises(ValueError, match="same length"):
            extract_tfidf_drivers(
                pd.Series(["headline one", "headline two"]),
                pd.Series(["Positive"]),
            )

    def test_bigrams_included(self, labelled_headlines):
        headlines, labels = labelled_headlines
        result = extract_tfidf_drivers(headlines, labels, n_top=20, ngram_range=(1, 2))
        has_bigram = result["term"].str.contains(" ").any()
        assert has_bigram, "Expected at least one bigram in results"


# ── Tests: explain_single_headline ───────────────────────────────────────────

class TestExplainSingleHeadline:
    def test_returns_dict(self):
        result = explain_single_headline("Apple earnings soar on record revenue")
        assert isinstance(result, dict)

    def test_values_are_floats(self):
        result = explain_single_headline("Stock crashes amid regulatory probe")
        for val in result.values():
            assert isinstance(val, float)

    def test_positive_headline_has_positive_words(self):
        result = explain_single_headline("Amazing record profits, investors celebrate")
        # At least one word should have a positive (>0) score
        assert any(v > 0 for v in result.values())

    def test_negative_headline_has_negative_words(self):
        result = explain_single_headline("Stock crashes amid massive losses and scandal")
        assert any(v < 0 for v in result.values())

    def test_respects_n_words_limit(self):
        result = explain_single_headline(
            "Apple earnings soar on record revenue beating all expectations", n_words=3
        )
        assert len(result) <= 3

    def test_empty_headline_returns_dict(self):
        result = explain_single_headline("")
        assert isinstance(result, dict)

    def test_whitespace_only_returns_dict(self):
        result = explain_single_headline("   ")
        assert isinstance(result, dict)


# ── Tests: compute_shap_values ────────────────────────────────────────────────

class TestComputeShapValues:
    def test_returns_none_when_shap_unavailable(self):
        """When shap module is not importable, function should return None."""
        with patch("src.explainability._SHAP_AVAILABLE", False):
            result = compute_shap_values(["Apple earnings beat"], model_pipeline=None)
            assert result is None

    def test_raises_when_shap_available_but_no_model(self):
        """When shap IS available but no model is passed, raises ValueError."""
        with patch("src.explainability._SHAP_AVAILABLE", True):
            with pytest.raises(ValueError, match="fitted sklearn Pipeline"):
                compute_shap_values(["headline"], model_pipeline=None)


# ── Tests: plot_feature_importance ────────────────────────────────────────────

class TestPlotFeatureImportance:
    def test_runs_without_error(self, labelled_headlines, tmp_path):
        """plot_feature_importance should not raise on valid input."""
        import matplotlib
        matplotlib.use("Agg")

        headlines, labels = labelled_headlines
        drivers = extract_tfidf_drivers(headlines, labels, n_top=5)
        save_path = str(tmp_path / "test_feature_importance.png")
        plot_feature_importance(drivers, top_n=5, save_path=save_path)
        assert os.path.exists(save_path)

    def test_handles_single_class(self, tmp_path):
        """Should not crash when all headlines belong to one class."""
        import matplotlib
        matplotlib.use("Agg")

        headlines = pd.Series(["Apple soars", "Tesla rallies", "Amazon beats"])
        labels = pd.Series(["Positive", "Positive", "Positive"])
        drivers = extract_tfidf_drivers(headlines, labels, n_top=3)
        plot_feature_importance(drivers, top_n=3, save_path=None)


# ── Tests: plot_signal_decomposition ─────────────────────────────────────────

class TestPlotSignalDecomposition:
    def test_runs_without_rsi(self, sample_merged_df, tmp_path):
        """Should run cleanly even without an RSI column."""
        import matplotlib
        matplotlib.use("Agg")

        save_path = str(tmp_path / "signal_decomp.png")
        plot_signal_decomposition(
            sample_merged_df,
            ticker="AAPL",
            save_path=save_path,
        )
        assert os.path.exists(save_path)

    def test_runs_with_rsi(self, sample_merged_df, tmp_path):
        """Should include the RSI panel when rsi_col is provided."""
        import matplotlib
        matplotlib.use("Agg")

        df = sample_merged_df.copy()
        np.random.seed(1)
        df["RSI_14"] = np.random.uniform(20, 80, len(df))

        save_path = str(tmp_path / "signal_decomp_rsi.png")
        plot_signal_decomposition(
            df,
            ticker="TSLA",
            rsi_col="RSI_14",
            save_path=save_path,
        )
        assert os.path.exists(save_path)
