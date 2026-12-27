# Monte Carlo Stock Simulator

Simulates thousands of possible price paths for a stock, reports the risk, and backtests whether the forecast ranges held up.

**[Play The Stock Table](https://the-stock-table.netlify.app)** | **[Analysis app](https://monte-carlo-simulation-1.streamlit.app/)** | **[How it works](#how-it-works)**

---

## The Stock Table

A casino-style game that teaches Monte Carlo without the jargon. Pick a real stock, bet fake chips on where its price lands a month later, and watch the real price cross 10,000 simulated futures. The date stays secret until the end.

- The odds come from the same GARCH model as the Python code, rewritten in JavaScript.
- Real past prices decide every round. Over 869 non-overlapping months from 10 stocks, 90.3% landed inside the simulated 90% range.
- It uses real casino tricks, such as near misses and surprise bonuses, then explains each one after it works on you.

The code is in [`casino/`](casino). Open `casino/index.html` in a browser to play it locally.

---

## Results

Each model forecast a 90% price range at past dates using only the data available then. A calibrated model captures the actual price 90% of the time and breaches its 95% VaR 5% of the time.

| Model     | Coverage (target 90%) | 95% VaR breaches (target 5%) | Interval score (lower is better) |
| --------- | --------------------- | ---------------------------- | -------------------------------- |
| Normal    | 92.9%                 | 3.6%                         | 36.5                             |
| Student-t | 92.4%                 | 3.8%                         | 36.2                             |
| GARCH     | 92.1%                 | 4.2%                         | 34.4                             |

2,166 non-overlapping forecasts per model: 8 tickers (AAPL, MSFT, NVDA, JPM, SPY, KO, XOM, RELIANCE.NS), horizons of 5, 20 and 60 trading days, prices from 2005 to 2025, 1,000-day lookback. All three models are slightly conservative. GARCH scored better than Normal in all 24 ticker/horizon combinations, but these stocks tend to move together, so that is weaker evidence than 24 independent wins. The tickers are well-known survivors, not a random sample.

---

## Features

- **Three models:** Normal, Student-t with tails fitted to the stock, and GARCH(1,1) with changing volatility
- **Risk measures:** Value at Risk, Expected Shortfall, maximum drawdown, Sharpe ratio
- **Validation dashboard:** non-overlapping backtests with Kupiec and Christoffersen tests
- **Model comparison:** interval score, which rewards ranges that are both narrow and right

---

## Quick Start

```bash
git clone https://github.com/XCODESSS/Monte-Carlo-Simulation
cd Monte-Carlo-Simulation
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `python -m pytest`, and the game's with `node --test casino/tests/engine.test.js`. `node casino/tests/history.js` repeats the check against real prices.

---

## How It Works

**`S(t+1) = S(t) × exp(μ + σ(t) × ε)`**

- `μ` is the mean daily log return. It already includes the `-σ²/2` term, so that term is not subtracted again.
- `ε` is a random shock with unit variance
- 90% ranges are the 5th to 95th percentile of the simulated prices

| Model     | Volatility `σ(t)`                              | Shock `ε`                                      |
| --------- | ---------------------------------------------- | ---------------------------------------------- |
| Normal    | Constant                                       | Normal                                         |
| Student-t | Constant                                       | Student-t, degrees of freedom fitted from data |
| GARCH     | Starts at today's level, reacts to each shock  | Normal                                         |

Backtest windows never overlap. Overlapping windows share returns, which makes coverage tests reject even a perfect model.

---

## Limitations

- **Direction:** the models measure uncertainty. They don't predict whether a price will rise or fall.
- **Drift:** forecasts assume the past average return continues, which is the least reliable input.
- **Shocks:** earnings, news and crashes are not modelled, so extreme events can exceed every range.
- **Long horizons:** ranges become very wide, and few independent 1-year windows exist to test them.

---

## When To Use This

**Good for:**

- Understanding price uncertainty ranges
- Risk assessment (VaR, downside scenarios)
- Comparing volatility across assets
- Educational purposes

**Not good for:**

- Trading signals
- Predicting direction
- Long-term forecasts (>3 months)

---

## Tech Stack

Python · NumPy · Pandas · SciPy · Streamlit · yfinance

---

## Contact

**Shreyarth** — [GitHub](https://github.com/XCODESSS)

Seeking Data Science / Financial Analysis internships for Summer 2026.

<div align="center">

### ⭐ If this helped you understand Monte Carlo simulations, please star the repo!

**Built with:** Python · NumPy · SciPy · Streamlit

</div>
