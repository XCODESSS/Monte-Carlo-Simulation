"""
Monte Carlo Stock Price Simulation
Properly structured with functions and modular design
"""

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from scipy.stats import t
import streamlit as st
from logger_config import setup_logger


# LOGGER

logger = setup_logger(__name__)

# CONFIGURATION

# Timeframe presets (trading days)
TIMEFRAMES = {
    '2_days': 2,
    '1_week': 5,
    '2_weeks': 10,
    '1_month': 20,
    '3_months': 60,
    '6_months': 120,
    '1_year': 252
}

# Return models offered by the app and the backtester
MODELS = ("Normal", "Student-t", "GARCH")

# Fewer returns than this cannot pin down GARCH's volatility dynamics
MIN_GARCH_RETURNS = 100

# Data Functions


@st.cache_data(ttl=3600, show_spinner=False)
def download_stock_data(ticker, start_date, end_date):
    """
    Download split- and dividend-adjusted daily prices from Yahoo Finance.

    Args:
        ticker: Stock symbol (e.g., 'AAPL', or 'RELIANCE.NS' for NSE stocks)
        start_date: Start date string (e.g., '2015-12-14')
        end_date: End date string (e.g., '2025-12-14')

    Returns:
        DataFrame with stock data (empty if the ticker has no data)

    Raises:
        ValueError: If ticker is empty or the data has no Close column
    """
    if not ticker or not str(ticker).strip():
        raise ValueError("Ticker cannot be empty")

    data = yf.download(
        ticker.strip().upper(),
        start=start_date,
        end=end_date,
        progress=False,
        auto_adjust=True,
    )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)

    if data.empty:
        return data

    if 'Close' not in data.columns:
        raise ValueError(f"Downloaded data for {ticker} is missing 'Close' price column.")

    return data.dropna(subset=['Close'])


def calculate_log_returns(data):
    """Daily log returns of the Close column as a numpy array."""
    close = data['Close'].dropna()
    if (close <= 0).any():
        raise ValueError("Prices must be positive")
    return np.diff(np.log(close.to_numpy(dtype=float)))


def calculate_statistics(data):
    """
    Calculate mean return and volatility from historical data
    
    Args:
        data: DataFrame with stock prices
    
    Returns:
        mu     -> mean of log returns
        sigma  -> std deviation of log returns
        starting_price -> last available close price
    
    Raises:
        ValueError: If data is empty or insufficient
    """
    if data.empty or len(data) < 2:
        raise ValueError("Insufficient data to calculate statistics. Need at least 2 data points.")
    
    if 'Close' not in data.columns:
        raise ValueError("Data must contain 'Close' column")
    
    returns = calculate_log_returns(data)

    if len(returns) < 2:
        raise ValueError("Insufficient data after calculating log returns")

    mu = returns.mean()
    sigma = returns.std(ddof=1)

    if np.isnan(mu) or np.isnan(sigma) or sigma == 0:
        raise ValueError("Invalid statistics calculated (NaN or zero volatility)")

    return {
        'mu': mu,
        'sigma': sigma,
        'starting_price': float(data['Close'].dropna().iloc[-1])
    }


# MODEL FITTING


def fit_student_t_df(returns):
    """
    Maximum-likelihood degrees of freedom for Student-t returns.

    Mean and variance are held at their sample values, matching how
    run_monte_carlo_student_t rescales its shocks. Lower = fatter tails;
    the upper limit of 100 is indistinguishable from Normal.
    """
    returns = np.asarray(returns, dtype=float)
    z = (returns - returns.mean()) / returns.std(ddof=1)

    def negative_log_likelihood(df):
        scale = np.sqrt((df - 2) / df)
        return -t.logpdf(z, df, scale=scale).sum()

    return float(
        minimize_scalar(negative_log_likelihood, bounds=(2.1, 100), method='bounded').x
    )


def fit_garch(returns):
    """
    Fit GARCH(1,1): var[t+1] = omega + alpha * shock[t]^2 + beta * var[t].

    Gaussian maximum likelihood with variance targeting: omega is set so the
    long-run variance equals the sample variance, leaving alpha and beta to
    estimate.

    Returns:
        dict with omega, alpha, beta and next_variance (tomorrow's variance)
    """
    returns = np.asarray(returns, dtype=float)
    if len(returns) < MIN_GARCH_RETURNS:
        raise ValueError(f"GARCH needs at least {MIN_GARCH_RETURNS} daily returns")

    long_run_variance = returns.var()
    if long_run_variance == 0:
        raise ValueError("GARCH needs non-zero volatility")
    # Unit-variance shocks keep the optimiser well scaled
    squared = (returns - returns.mean()) ** 2 / long_run_variance

    def variances(alpha, beta):
        """Conditional variance for each day plus the day after the sample."""
        later, _ = lfilter(
            [1], [1, -beta], (1 - alpha - beta) + alpha * squared, zi=[beta]
        )
        return np.concatenate(([1.0], later))

    # persistence = alpha + beta < 1 keeps the process stationary
    def negative_log_likelihood(params):
        persistence, alpha_share = params
        alpha = persistence * alpha_share
        var = variances(alpha, persistence - alpha)[:-1]
        return 0.5 * np.mean(np.log(var) + squared / var)

    fits = [
        minimize(
            negative_log_likelihood, start,
            bounds=[(0.0, 0.999), (0.0, 1.0)], method='L-BFGS-B',
        )
        for start in [(0.97, 0.08), (0.85, 0.2), (0.3, 0.5)]
    ]
    persistence, alpha_share = min(fits, key=lambda fit: fit.fun).x
    alpha = persistence * alpha_share
    beta = persistence - alpha

    return {
        'omega': float((1 - persistence) * long_run_variance),
        'alpha': float(alpha),
        'beta': float(beta),
        'next_variance': float(variances(alpha, beta)[-1] * long_run_variance),
    }


# SIMULATION FUNCTIONS


def _validate_simulation_inputs(starting_price, num_days, num_simulations, sigma=None):
    if starting_price <= 0:
        raise ValueError("Starting price must be positive")
    if num_days <= 0 or num_simulations <= 0:
        raise ValueError("num_days and num_simulations must be positive")
    if sigma is not None and sigma <= 0:
        raise ValueError("Volatility must be positive")


def _build_price_paths(starting_price, log_returns):
    """Turn (sims x days) log returns into (sims x days + 1) price paths."""
    num_simulations, num_days = log_returns.shape
    price_paths = np.empty((num_simulations, num_days + 1))
    price_paths[:, 0] = starting_price
    price_paths[:, 1:] = starting_price * np.exp(np.cumsum(log_returns, axis=1))
    return price_paths


# All simulators below use mu as the daily drift directly. mu is the mean of
# LOG returns, which already equals (arithmetic drift - sigma^2 / 2), so
# subtracting sigma^2 / 2 again would bias every forecast downward.


def run_monte_carlo(starting_price, mu, sigma, num_days, num_simulations, distribution="Normal", df=None):
    """
    Run Monte Carlo simulation using Geometric Brownian Motion

    Args:
        starting_price: Initial stock price
        mu: Mean of daily log returns
        sigma: Standard deviation of daily log returns
        num_days: Number of days to simulate
        num_simulations: Number of simulation paths
        distribution: Distribution type ("Normal" or "Student-t (Fat Tails)")
        df: Degrees of freedom for Student-t distribution (required if distribution is Student-t)

    Returns:
        2D numpy array of price paths, num_simulations x (num_days + 1).
        Column 0 is the starting price.

    Raises:
        ValueError: If parameters are invalid
    """
    if distribution == "Student-t (Fat Tails)":
        return run_monte_carlo_student_t(starting_price, mu, sigma, num_days, num_simulations, df=df)

    _validate_simulation_inputs(starting_price, num_days, num_simulations, sigma)
    shocks = np.random.normal(0, 1, (num_simulations, num_days))
    return _build_price_paths(starting_price, mu + sigma * shocks)


def run_monte_carlo_student_t(
    starting_price: float,
    mu: float,
    sigma: float,
    num_days: int,
    num_simulations: int,
    df: float = 7
) -> np.ndarray:
    """Same as run_monte_carlo, with fat-tailed shocks rescaled to unit variance."""
    _validate_simulation_inputs(starting_price, num_days, num_simulations, sigma)
    if df is None or df <= 2:
        raise ValueError("Student-t distribution requires df > 2")

    shocks = t.rvs(df, size=(num_simulations, num_days)) / np.sqrt(df / (df - 2))
    return _build_price_paths(starting_price, mu + sigma * shocks)


def run_monte_carlo_garch(
    starting_price: float,
    mu: float,
    garch: dict,
    num_days: int,
    num_simulations: int
) -> np.ndarray:
    """
    Monte Carlo with GARCH(1,1) volatility: starts from today's volatility and
    lets each path's volatility react to its own shocks.

    Args:
        garch: Output of fit_garch
    """
    _validate_simulation_inputs(starting_price, num_days, num_simulations)

    shocks = np.random.normal(0, 1, (num_simulations, num_days))
    variance = np.full(num_simulations, garch['next_variance'])
    for day in range(num_days):
        shocks[:, day] *= np.sqrt(variance)
        variance = (
            garch['omega']
            + garch['alpha'] * shocks[:, day] ** 2
            + garch['beta'] * variance
        )
    return _build_price_paths(starting_price, mu + shocks)


def simulate_model(model, data, num_days, num_simulations, df=None):
    """
    Fit one of MODELS to historical prices and simulate it.

    Args:
        model: "Normal", "Student-t" or "GARCH"
        data: DataFrame with a Close column
        df: Student-t degrees of freedom; None fits it from the data

    Returns:
        (price paths, fitted parameters)
    """
    params = calculate_statistics(data)
    price, mu, sigma = params['starting_price'], params['mu'], params['sigma']

    if model == "Normal":
        paths = run_monte_carlo(price, mu, sigma, num_days, num_simulations)
    elif model == "Student-t":
        params['df'] = df if df is not None else fit_student_t_df(calculate_log_returns(data))
        paths = run_monte_carlo_student_t(
            price, mu, sigma, num_days, num_simulations, df=params['df']
        )
    elif model == "GARCH":
        params['garch'] = fit_garch(calculate_log_returns(data))
        paths = run_monte_carlo_garch(price, mu, params['garch'], num_days, num_simulations)
    else:
        raise ValueError(f"Unknown model: {model}")

    logger.info(
        f"Simulated {model}: price={price:.2f}, μ={mu:.6f}, σ={sigma:.6f}, "
        f"days={num_days}, sims={num_simulations}"
    )
    return paths, params


# ANALYSIS FUNCTIONS


def calculate_metrics(
    simulations: np.ndarray,
    starting_price: float,
    mu: float,
    sigma: float,
    num_days: int,
    risk_free_rate: float = 0.05
) -> dict:
    """
    Calculate all risk metrics from simulation results
    
    """

    final_prices = simulations[:, -1]
    

    mean_final_price = np.mean(final_prices)
    lower_bound = np.percentile(final_prices, 5)
    upper_bound = np.percentile(final_prices, 95)
    

    var_95_loss = starting_price - lower_bound
    var_99_loss = starting_price - np.percentile(final_prices, 1)
    

    log_total_return = np.log(mean_final_price / starting_price)
    annual_log_return = log_total_return * (252 / num_days)
    annual_volatility = sigma * np.sqrt(252)
    sharpe_ratio_post = (
        (annual_log_return - risk_free_rate) / annual_volatility
        if annual_volatility != 0 else 0.0
    )

    daily_rf = risk_free_rate / 252
    sharpe_ratio_ante = (mu - daily_rf) / sigma * np.sqrt(252) if sigma != 0 else 0.0

    prob_profit = (final_prices > starting_price).mean() * 100
    prob_loss = (final_prices < starting_price).mean() * 100

    # Expected Shortfall: average loss in the worst 5% / 1% of outcomes
    es_95_loss = starting_price - final_prices[final_prices <= lower_bound].mean()
    es_99_loss = starting_price - final_prices[
        final_prices <= np.percentile(final_prices, 1)
    ].mean()

    # Worst peak-to-trough fall along each path, as a fraction of the peak
    running_peak = np.maximum.accumulate(simulations, axis=1)
    max_drawdowns = (1 - simulations / running_peak).max(axis=1)

    returns = (final_prices - starting_price) / starting_price
    avg_gain = returns[returns > 0].mean() if (returns > 0).any() else 0.0
    avg_loss = returns[returns < 0].mean() if (returns < 0).any() else 0.0

    
    return {
        'mean_final_price': mean_final_price,
        'median_final_price': np.median(final_prices),
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'var_95_loss': var_95_loss,
        'var_99_loss': var_99_loss,
        'es_95_loss': es_95_loss,
        'es_99_loss': es_99_loss,
        'median_max_drawdown': np.median(max_drawdowns),
        'worst_max_drawdown': np.percentile(max_drawdowns, 95),
        'sharpe_ratio_post': sharpe_ratio_post,
        'sharpe_ratio_ante': sharpe_ratio_ante,
        'prob_profit': prob_profit,
        'prob_loss': prob_loss,
        'avg_gain': avg_gain,
        'avg_loss': avg_loss
    }

# VISUALIZATION FUNCTIONS


def plot_simulation(simulations, metrics, starting_price, sigma, ticker, num_days, num_simulations):

    BG_COLOR = '#000000'
    GRID_COLOR = '#262626'
    TEXT_COLOR = '#FFFFFF'
    AMBER = '#FF9900'
    RISK_RED = '#FF3333'
    SILVER = '#d9d9d9'   

    fig = plt.figure(figsize=(16, 9), facecolor=BG_COLOR, dpi=120)
    gs = gridspec.GridSpec(
        1, 4,
        width_ratios=[3, 3, 3, 1],
        wspace=0.08
    )

    # --- MAIN PRICE PATHS ---
    ax1 = plt.subplot(gs[0, :3])
    ax1.set_facecolor(BG_COLOR)
    days_array = np.arange(num_days + 1)  # day 0 is the starting price

    # Plot faint silver paths
    num_paths_to_plot = min(120, len(simulations))
    for i in range(num_paths_to_plot):
        ax1.plot(
            days_array,
            simulations[i],
            color=SILVER,
            alpha=0.03,
            linewidth=0.7,
            zorder=1
        )

    # Percentiles
    percentiles = np.percentile(simulations, [5, 50, 95], axis=0)

    ax1.fill_between(
        days_array,
        percentiles[0],
        percentiles[2],
        color=AMBER,
        alpha=0.12,
        zorder=2
    )

    ax1.plot(
        days_array,
        percentiles[1],
        color=AMBER,
        linewidth=2.5,
        label='MEDIAN PROJECTION',
        zorder=5
    )

    ax1.axhline(
        y=starting_price,
        color=TEXT_COLOR,
        linestyle='--',
        linewidth=0.8,
        alpha=0.4,
        zorder=3
    )

    # --- DISTRIBUTION ---
    ax2 = plt.subplot(gs[0, 3])
    ax2.set_facecolor(BG_COLOR)
    final_prices = simulations[:, -1]

    n, bins, patches = ax2.hist(
        final_prices,
        bins=45,
        orientation='horizontal',
        color=AMBER,
        alpha=0.7,
        edgecolor=BG_COLOR,
        linewidth=0.2
    )

    for i in range(len(patches)):
        if bins[i] < starting_price:
            patches[i].set_facecolor(RISK_RED)
            patches[i].set_alpha(0.6)

    ax2.axhline(y=metrics['mean_final_price'], color=TEXT_COLOR, linewidth=1.5)
    ax2.axhline(y=metrics['lower_bound'], color=RISK_RED, linestyle=':', linewidth=1.5)
    ax2.axhline(y=metrics['upper_bound'], color=AMBER, linestyle=':', linewidth=1.5)

    # --- STYLING ---
    for ax in [ax1, ax2]:
        ax.tick_params(axis='both', colors=TEXT_COLOR, labelsize=9)
        ax.grid(True, color=GRID_COLOR, linewidth=0.5, alpha=0.3)

        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_COLOR)
            spine.set_linewidth(1.2)

    ax1.set_title(
        f"{ticker} // MONTE CARLO SIMULATION ANALYSIS",
        loc='left',
        color=AMBER,
        fontsize=15,
        fontweight='bold',
        pad=25
    )

    ax1.set_ylabel("PRICE ($)", color=TEXT_COLOR, fontsize=10, fontweight='bold')
    ax1.set_xlabel("TRADING DAYS", color=TEXT_COLOR, fontsize=10, fontweight='bold')

    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_xlabel("FREQ", color=TEXT_COLOR, fontsize=9)

    return fig



def print_results(ticker, metrics, num_days):
    """
    Print formatted results to console
    
    Args:
        ticker: Stock symbol
        metrics: Dictionary of calculated metrics
        num_days: Number of days simulated
    """
    print(f"\n{'='*60}")
    print(f"MONTE CARLO SIMULATION RESULTS: {ticker}")
    print(f"{'='*60}")
    print(f"Forecast Period: {num_days} trading days")
    print(f"\nPRICE PREDICTIONS:")
    print(f"  Mean Final Price:        {metrics['mean_final_price']:.2f}")
    print(f"  90% Confidence Interval: [{metrics['lower_bound']:.2f}, {metrics['upper_bound']:.2f}]")
    print(f"\nRISK METRICS:")
    print(f"  Value at Risk (95%):     {metrics['var_95_loss']:.2f}")
    print(f"  Value at Risk (99%):     {metrics['var_99_loss']:.2f}")
    print(f"  Expected Shortfall (95%): {metrics['es_95_loss']:.2f}")
    print(f"  Sharpe Ratio (Ex-Ante):  {metrics['sharpe_ratio_ante']:.2f}")
    print(f"  Sharpe Ratio (Ex-Post):  {metrics['sharpe_ratio_post']:.2f}")

    print(f"\nPROBABILITIES:")
    print(f"  Probability of Profit:   {metrics['prob_profit']:.1f}%")
    print(f"  Probability of Loss:     {metrics['prob_loss']:.1f}%")
    print(f"  Average Gain:            {metrics['avg_gain']:.2%}")
    print(f"  Average Loss:            {metrics['avg_loss']:.2%}")
    print(f"{'='*60}\n")


# MAIN EXECUTION


def main():
    """
    Main function to run the Monte Carlo simulation
    """
    # Configuration
    ticker = 'NVDA'
    start_date = '2015-12-14'
    end_date = '2025-12-14'
    timeframe = '1_year'  # Change this to any key from TIMEFRAMES
    num_simulations = 1000
    

    num_days = TIMEFRAMES[timeframe]
    
    print(f"Downloading data for {ticker}...")
    data = download_stock_data(ticker, start_date, end_date)
    
    print("Calculating statistics...")
    stats = calculate_statistics(data)
    
    print(f"Running {num_simulations} Monte Carlo simulations for {num_days} days...")
    simulations = run_monte_carlo(
        stats['starting_price'],
        stats['mu'],
        stats['sigma'],
        num_days,
        num_simulations
    )
    
    print("Analyzing results...")
    metrics = calculate_metrics(
        simulations,
        stats['starting_price'],
        stats['mu'],
        stats['sigma'],
        num_days
    )
    

    print_results(ticker, metrics, num_days)

    plot_simulation(
        simulations,
        metrics,
        stats['starting_price'],
        stats['sigma'],
        ticker,
        num_days,
        num_simulations
    )


if __name__ == "__main__":
    main()
