"""Loads and runs both website pages with synthetic prices."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from Monte_Carlo import MODELS

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def fake_prices(monkeypatch):
    def download(ticker, start, end, **kwargs):
        index = pd.bdate_range(start, end)
        returns = np.random.default_rng(1).normal(0.0005, 0.015, len(index))
        return pd.DataFrame({"Close": 100 * np.exp(returns.cumsum())}, index=index)

    st.cache_data.clear()
    monkeypatch.setattr("yfinance.download", download)
    yield
    st.cache_data.clear()


def assert_clean(app):
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]


@pytest.mark.parametrize("choice", ["Compare all", *MODELS])
def test_simulator_runs(choice):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value(choice).run()
    app.sidebar.button[0].click().run()
    assert_clean(app)
    labels = [m.label for m in app.metric]
    expected = len(MODELS) if choice == "Compare all" else 1
    assert labels.count("Expected Shortfall") == expected


@pytest.mark.parametrize("timeframe", ["1_week", "1_year"])
def test_validation_runs(timeframe):
    app = AppTest.from_file(
        str(ROOT / "pages" / "Validation.py"), default_timeout=60
    ).run()
    app.slider[0].set_value(30)
    app.selectbox[0].set_value(timeframe).run()
    app.button[0].click().run()
    assert_clean(app)
    assert {f"{model} coverage" for model in MODELS} <= {m.label for m in app.metric}
    # Only a handful of independent 1-year windows exist, and the page says so
    assert bool(app.warning) == (timeframe == "1_year")
