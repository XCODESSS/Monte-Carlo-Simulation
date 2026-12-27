"""Checks that the models are statistically right, not just the right shape."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from Monte_Carlo import (
    MODELS,
    calculate_metrics,
    fit_garch,
    fit_student_t_df,
    run_monte_carlo,
    run_monte_carlo_garch,
    run_monte_carlo_student_t,
    simulate_model,
)


def garch_returns(n, omega, alpha, beta):
    returns = np.empty(n)
    variance = omega / (1 - alpha - beta)
    for i in range(n):
        returns[i] = np.sqrt(variance) * np.random.normal()
        variance = omega + alpha * returns[i] ** 2 + beta * variance
    return returns


@pytest.mark.parametrize("simulate", [run_monte_carlo, run_monte_carlo_student_t])
def test_simulated_log_return_matches_historical_mean(simulate):
    """Guards against subtracting sigma^2/2 from a mean of log returns."""
    mu, sigma, days = 0.001, 0.03, 252
    paths = simulate(100, mu, sigma, days, 20000)
    log_returns = np.log(paths[:, -1] / 100)
    standard_error = sigma * np.sqrt(days / 20000)
    assert abs(log_returns.mean() - mu * days) < 4 * standard_error
    assert log_returns.std() == pytest.approx(sigma * np.sqrt(days), rel=0.05)


def test_fit_student_t_recovers_degrees_of_freedom():
    returns = 0.01 * t.rvs(5, size=20000, random_state=1)
    assert fit_student_t_df(returns) == pytest.approx(5, abs=0.7)


def test_fit_student_t_on_normal_returns_is_near_normal():
    assert fit_student_t_df(np.random.normal(0, 0.01, 5000)) > 30


def test_fit_garch_recovers_parameters():
    fit = fit_garch(garch_returns(20000, 2e-6, 0.08, 0.90))
    assert fit["alpha"] == pytest.approx(0.08, abs=0.02)
    assert fit["beta"] == pytest.approx(0.90, abs=0.03)


def test_fit_garch_next_variance_reacts_to_recent_shocks():
    returns = garch_returns(2000, 2e-6, 0.08, 0.90)
    shocked = np.append(returns, [0.08, -0.08])
    assert fit_garch(shocked)["next_variance"] > 2 * returns.var()


def test_fit_garch_needs_enough_data():
    with pytest.raises(ValueError, match="at least"):
        fit_garch(np.random.normal(0, 0.01, 50))


def test_garch_simulation_starts_at_current_volatility():
    garch = {"omega": 2e-6, "alpha": 0.08, "beta": 0.90, "next_variance": 0.0009}
    paths = run_monte_carlo_garch(100, 0.0, garch, 5, 20000)
    assert paths.shape == (20000, 6)
    assert np.log(paths[:, 1] / 100).std() == pytest.approx(0.03, rel=0.05)


def test_simulate_model_runs_every_model(sample_stock_data):
    prices = 100 * np.exp(np.random.normal(0, 0.01, 300).cumsum())
    data = pd.DataFrame({"Close": prices})
    for model in MODELS:
        paths, params = simulate_model(model, data, 10, 200)
        assert paths.shape == (200, 11)
        assert params["starting_price"] == pytest.approx(prices[-1])


def test_simulate_model_rejects_unknown_model(sample_stock_data):
    with pytest.raises(ValueError, match="Unknown model"):
        simulate_model("Magic", sample_stock_data, 10, 100)


def test_expected_shortfall_and_drawdown():
    # Final prices 1..100 after a peak of 200
    finals = np.arange(1, 101, dtype=float)
    paths = np.column_stack([np.full(100, 100.0), np.full(100, 200.0), finals])
    metrics = calculate_metrics(paths, 100, 0.001, 0.02, 2)
    # The 5th percentile is 5.95, so the tail is 1..5, averaging 3
    assert metrics["es_95_loss"] == pytest.approx(97)
    assert metrics["es_95_loss"] >= metrics["var_95_loss"]
    assert metrics["median_max_drawdown"] == pytest.approx(1 - 50.5 / 200)
