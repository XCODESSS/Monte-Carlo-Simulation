"""
Backtest engine: refits each model at past dates using only the data available
then, and records whether the realised price landed inside the forecast interval.
"""

import numpy as np
import pandas as pd

from Monte_Carlo import MIN_GARCH_RETURNS, simulate_model

MIN_HISTORY = 30
DEFAULT_HISTORY = 252  # first test waits for a year of prices when no lookback is set


def select_test_indices(num_prices, num_days, num_tests, min_history):
    """
    Evenly spaced forecast origins whose forecast windows never overlap.

    Overlapping windows share returns, so their hits and misses are correlated
    and the coverage tests reject even a perfect model. Returns fewer than
    num_tests when the history is too short to fit that many windows.
    """
    first = min_history - 1
    last = num_prices - 1 - num_days
    if num_tests < 1 or last < first:
        return []
    step = max(num_days, (last - first) // max(num_tests - 1, 1))
    return list(range(last, first - 1, -step))[:num_tests][::-1]


def run_backtest(
    data, num_days, num_tests, models, lookback_days=None, df=None,
    num_simulations=2000, on_progress=None,
):
    """
    Backtest several models on the same forecast dates.

    Args:
        data: DataFrame of prices with a DatetimeIndex and a Close column
        num_days: Forecast horizon in trading days
        num_tests: Maximum number of forecasts
        models: Names from Monte_Carlo.MODELS
        lookback_days: Prices used for each fit; None uses all earlier prices
        df: Student-t degrees of freedom; None refits it at every test date
        on_progress: Optional callback(completed, total)

    Returns:
        dict of model name -> DataFrame with one row per forecast
        (empty DataFrames if the history is too short)
    """
    min_history = lookback_days or DEFAULT_HISTORY
    # Prices, not returns, so one more than the model needs
    required = MIN_GARCH_RETURNS + 1 if "GARCH" in models else MIN_HISTORY
    if min_history < required:
        raise ValueError(f"Lookback must be at least {required} days for these models")

    indices = select_test_indices(len(data), num_days, num_tests, min_history)
    rows = {model: [] for model in models}

    for done, i in enumerate(indices, start=1):
        start = i + 1 - lookback_days if lookback_days else 0
        history = data.iloc[start:i + 1]
        actual = float(data["Close"].iloc[i + num_days])

        for model in models:
            paths, params = simulate_model(
                model, history, num_days, num_simulations, df=df
            )
            lower, upper = np.percentile(paths[:, -1], [5, 95])
            rows[model].append({
                "Test Date": data.index[i].strftime("%Y-%m-%d"),
                "Forecast Date": data.index[i + num_days].strftime("%Y-%m-%d"),
                "Starting Price": params["starting_price"],
                "Actual Price": actual,
                "Lower Bound": lower,
                "Upper Bound": upper,
                "Within Bounds": bool(lower <= actual <= upper),
                "VaR Breach": bool(actual < lower),
                "mu": params["mu"],
                "Volatility": params["sigma"] * np.sqrt(252) * 100,
            })
        if on_progress:
            on_progress(done, len(indices))

    return {model: pd.DataFrame(model_rows) for model, model_rows in rows.items()}
