"""Tests for the backtest engine and calibration statistics."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

import backtest
from backtest import run_backtest, select_test_indices
from Calibration import (
    calculate_calibration_metrics,
    calculate_rolling_coverage,
    christoffersen_test,
    identify_failure_patterns,
    interval_score,
    kupiec_test,
)
from Monte_Carlo import MODELS


@pytest.fixture
def prices():
    returns = np.random.normal(0.0005, 0.01, 1500)
    return pd.DataFrame(
        {"Close": 100 * np.exp(returns.cumsum())},
        index=pd.bdate_range("2015-01-01", periods=1500),
    )


@pytest.mark.parametrize("num_days", [2, 20, 252])
def test_windows_never_overlap_and_stay_in_range(num_days):
    indices = select_test_indices(2000, num_days, 100, min_history=252)
    assert 0 < len(indices) <= 100
    assert min(indices) >= 251
    assert max(indices) + num_days <= 1999
    assert (np.diff(indices) >= num_days).all()


def test_no_windows_when_history_is_too_short():
    assert select_test_indices(260, 20, 100, min_history=252) == []


def test_backtest_only_sees_the_past(prices, monkeypatch):
    seen = []
    original = backtest.simulate_model

    def spy(model, history, *args, **kwargs):
        seen.append(history)
        return original(model, history, *args, **kwargs)

    monkeypatch.setattr(backtest, "simulate_model", spy)
    df = run_backtest(prices, 20, 10, ["Normal"], lookback_days=252)["Normal"]

    assert len(df) == len(seen) == 10
    for history, (_, row) in zip(seen, df.iterrows()):
        assert len(history) == 252
        assert history.index[-1].strftime("%Y-%m-%d") == row["Test Date"]
        origin = prices.index.get_loc(history.index[-1])
        assert row["Actual Price"] == pytest.approx(prices["Close"].iloc[origin + 20])


def test_all_models_are_calibrated_on_well_behaved_data(prices):
    results = run_backtest(prices, 5, 100, MODELS, lookback_days=500)
    assert set(results) == set(MODELS)
    for df in results.values():
        assert 80 <= df["Within Bounds"].mean() * 100 <= 98


def test_backtest_rejects_lookback_too_short_for_garch(prices):
    with pytest.raises(ValueError, match="Lookback"):
        run_backtest(prices, 5, 10, ["GARCH"], lookback_days=60)


def test_kupiec_known_values():
    exact = kupiec_test(np.r_[np.ones(5), np.zeros(95)], 0.05)
    assert exact["statistic"] == pytest.approx(0, abs=1e-9)
    none = kupiec_test(np.zeros(100), 0.05)
    assert none["statistic"] == pytest.approx(-200 * np.log(0.95))
    assert none["p_value"] == pytest.approx(chi2.sf(none["statistic"], 1))


def test_christoffersen_detects_clustering_and_wrong_rate():
    spread = np.tile(np.r_[1, np.zeros(9)], 10)
    clustered = np.r_[np.ones(10), np.zeros(90)]
    assert christoffersen_test(spread)["independent"]
    assert not christoffersen_test(clustered)["independent"]
    # No misses at all is a coverage failure, even though nothing clusters
    assert christoffersen_test(np.zeros(100))["p_value"] < 0.05


def make_results(lower, upper, actual):
    n = len(actual)
    df = pd.DataFrame({
        "Test Date": pd.date_range("2020-01-01", periods=n).strftime("%Y-%m-%d"),
        "Starting Price": 100.0, "Lower Bound": lower, "Upper Bound": upper,
        "Actual Price": actual, "Volatility": 20.0,
    })
    df["Within Bounds"] = df["Actual Price"].between(df["Lower Bound"], df["Upper Bound"])
    return df


def test_interval_score_does_not_reward_width():
    actual = [95.0, 100.0, 105.0]
    assert interval_score(make_results(90.0, 110.0, actual)) == pytest.approx(20)
    assert interval_score(make_results(50.0, 150.0, actual)) == pytest.approx(100)
    # One miss by 10 with a 90% interval costs 20 * 10
    assert interval_score(make_results(90.0, 110.0, [80.0])) == pytest.approx(220)


def test_calibration_reports_hits_and_misses():
    df = make_results(90.0, 110.0, [100.0] * 9 + [60.0])
    metrics = calculate_calibration_metrics(df)
    assert metrics["overall_hit_rate"] == pytest.approx(90)
    assert metrics["worst_misses"][0]["Miss Magnitude"] == pytest.approx(30)
    assert identify_failure_patterns(df)["major_failures"] == 1
    assert calculate_rolling_coverage(df)["min_coverage"] == pytest.approx(80)
