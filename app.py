"""
Monte Carlo Stock Price Simulator - Streamlit App
Main interface for running single or comparative Monte Carlo simulations.
"""

# ── Imports
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

from Monte_Carlo import (
    MODELS,
    TIMEFRAMES,
    download_stock_data,
    calculate_metrics,
    plot_simulation,
    simulate_model,
)
from logger_config import setup_logger

logger = setup_logger(__name__)


# ── Page Config & Global Styles 
st.set_page_config(layout="wide", page_title="Monte Carlo Stock Simulator")

plt.rcParams.update(
    {
        "figure.facecolor": "#0e1117",
        "axes.facecolor": "#0e1117",
        "savefig.facecolor": "#0e1117",
        "text.color": "white",
        "axes.labelcolor": "white",
        "xtick.color": "white",
        "ytick.color": "white",
        "axes.edgecolor": "#2d2d2d",
        "grid.color": "#2d2d2d",
    }
)
sns.set_style(
    "darkgrid",
    {"axes.facecolor": "#0e1117", "figure.facecolor": "#0e1117"},
)

# ── Chart Style Constants 
BLUE = "#4A90E2"
RED = "#E74C3C"
GREEN = "#2ECC71"
GOLD = "#FFD700"
BG = "#0e1117"
GRID = "#2d2d2d"
PANEL_BG = "#1e1e1e"
MODEL_COLORS = {"Normal": BLUE, "Student-t": RED, "GARCH": GREEN}


# ── Helper: style a matplotlib axis for dark theme
def style_axis(ax):
    """Apply consistent dark-theme styling to a matplotlib axis."""
    ax.set_facecolor(BG)
    ax.grid(True, alpha=0.3, color=GRID)
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)


# ── Helper: build a single-model price-path chart
def plot_price_paths(ax, days_array, simulations, color, title, starting_price):
    """Plot simulation paths, percentile bands, and median on an axis."""
    num_paths = min(200, len(simulations))
    ax.plot(
        days_array,
        simulations[:num_paths].T,
        color=color,
        alpha=0.05,
        linewidth=0.5,
        zorder=1,
    )

    p5, p50, p95 = np.percentile(simulations, [5, 50, 95], axis=0)
    ax.fill_between(
        days_array, p5, p95, color=color, alpha=0.3, label="90% CI", zorder=2
    )
    ax.plot(
        days_array, p50, color="#FFFFFF", linewidth=3, label="Median", zorder=4
    )
    ax.axhline(
        y=starting_price,
        color=GOLD,
        linestyle="--",
        linewidth=2,
        alpha=0.8,
        label="Start Price",
        zorder=3,
    )

    ax.set_title(
        title, fontsize=14, fontweight="bold", pad=10, color="white"
    )
    ax.set_ylabel("Price ($)", fontsize=11, fontweight="bold", color="white")
    ax.set_xlabel("Trading Days", fontsize=11, fontweight="bold", color="white")
    ax.legend(
        loc="upper left",
        fontsize=9,
        facecolor=PANEL_BG,
        edgecolor=GRID,
        framealpha=0.95,
        labelcolor="white",
    )
    style_axis(ax)


#  SIDEBAR – User Configuration
st.title("Monte Carlo Stock Price Simulator")

with st.sidebar:
    st.header("Configuration")

    # ── Ticker & API Key
    ticker = st.text_input("Stock Ticker", value="AAPL")

    # ── Forecast Period
    st.subheader("📅 Forecast Period")
    use_custom_days = st.checkbox("Use custom number of days")

    if use_custom_days:
        num_days = st.number_input(
            "Number of Trading Days", min_value=1, max_value=365, value=20
        )
        timeframe_label = f"{num_days} days"
    else:
        timeframe = st.selectbox(
            "Forecast Timeframe",
            list(TIMEFRAMES.keys()),
            index=list(TIMEFRAMES).index("1_month"),
            format_func=lambda name: name.replace("_", " "),
        )
        num_days = TIMEFRAMES[timeframe]
        timeframe_label = timeframe.replace("_", " ")

    # ── Return Model
    st.subheader("📊 Return Model")
    model_choice = st.radio(
        "Model",
        ["Compare all", *MODELS],
        captions=[
            "Run all three side by side",
            "Constant volatility, thin tails",
            "Constant volatility, more extreme days",
            "Volatility starts at today's level and changes",
        ],
        label_visibility="collapsed",
    )
    models = list(MODELS) if model_choice == "Compare all" else [model_choice]

    df_val = None
    if "Student-t" in models and not st.checkbox(
        "Fit Student-t tails from the data",
        value=True,
        help="Estimates how extreme this stock's daily moves are",
    ):
        df_val = st.slider(
            "Degrees of Freedom",
            min_value=3,
            max_value=30,
            value=7,
            help="Lower values = fatter tails",
        )

    # ── Simulation Count
    st.subheader("🔢 Simulations")
    num_simulations = st.slider(
        "Number of Simulations",
        min_value=100,
        max_value=10000,
        value=1000,
        step=100,
    )

    st.divider()
    run_button = st.button(
        "🚀 Run Simulation", type="primary"
    )


#  MAIN PANEL – Simulation Execution & Results
if run_button:

    # ── 1. Download Data
    with st.spinner("Downloading stock data..."):
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365 * 10)
        try:
            data = download_stock_data(
                ticker,
                start_date.strftime("%Y-%m-%d"),
                end_date.strftime("%Y-%m-%d"),
            )
            if data.empty:
                st.error(f"❌ No data found for ticker '{ticker}'.")
                st.stop()
        except Exception as e:
            st.error(f"❌ Error downloading data: {str(e)}")
            st.info(
                "💡 Tip: Use a valid stock ticker (e.g., AAPL, MSFT, GOOGL)"
            )
            st.stop()

    # ── 2. Fit & Simulate
    paths, params, metrics = {}, {}, {}
    try:
        with st.spinner(f"Running {num_simulations} simulations per model..."):
            for model in models:
                paths[model], params[model] = simulate_model(
                    model, data, num_days, num_simulations, df=df_val
                )
                metrics[model] = calculate_metrics(
                    paths[model],
                    params[model]["starting_price"],
                    params[model]["mu"],
                    params[model]["sigma"],
                    num_days,
                )
    except ValueError as e:
        logger.exception("Simulation failed")
        st.error(f"❌ {e}")
        st.stop()

    starting_price = params[models[0]]["starting_price"]

    # ── 3. Headline
    st.subheader(f"{ticker.upper()} over {timeframe_label}")
    st.caption(
        f"Last close ${starting_price:.2f} on {data.index[-1]:%d %b %Y}. "
        f"Fitted to {len(data):,} days of prices."
    )

    def loss(amount):
        """Loss as % of today's price; negative means a gain."""
        return f"{amount / starting_price * 100:.1f}%"

    for model in models:
        m = metrics[model]
        if len(models) > 1:
            st.markdown(f"**{model}**")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Median Price",
            f"${m['median_final_price']:.2f}",
            f"{(m['median_final_price'] / starting_price - 1) * 100:+.1f}%",
        )
        c2.metric(
            "90% Range", f"${m['lower_bound']:.0f} – ${m['upper_bound']:.0f}"
        )
        c3.metric(
            "Value at Risk (95%)",
            loss(m["var_95_loss"]),
            help="1 in 20 simulated outcomes lose more than this",
        )
        c4.metric(
            "Expected Shortfall",
            loss(m["es_95_loss"]),
            help="Average loss across those worst 1 in 20 outcomes",
        )
        c5.metric(
            "Typical Max Drawdown",
            f"{m['median_max_drawdown'] * 100:.1f}%",
            help="Median worst fall from a peak along the way",
        )

    # ── 4. What the models learned
    notes = []
    if "Student-t" in models:
        source = "set by you" if df_val is not None else "fitted"
        notes.append(
            f"**Student-t:** {params['Student-t']['df']:.1f} degrees of freedom "
            f"({source}). Around 3–5 means frequent extreme days; above 30 is "
            "close to Normal."
        )
    if "GARCH" in models:
        garch = params["GARCH"]["garch"]
        now = np.sqrt(garch["next_variance"] * 252) * 100
        usual = params["GARCH"]["sigma"] * np.sqrt(252) * 100
        notes.append(
            f"**GARCH:** volatility is {now:.0f}% a year right now, against a "
            f"long-run {usual:.0f}%, so its short-term range is "
            f"{'wider' if now > usual else 'narrower'} than Normal's."
        )
    if notes:
        st.info("\n\n".join(notes))

    # ── 5. Price Paths
    if len(models) == 1:
        model = models[0]
        fig = plot_simulation(
            paths[model],
            metrics[model],
            starting_price,
            params[model]["sigma"],
            ticker.upper(),
            num_days,
            num_simulations,
        )
        st.pyplot(fig)
        plt.close(fig)
    else:
        days_array = np.arange(num_days + 1)  # day 0 is the starting price
        fig, axes = plt.subplots(
            1, len(models), figsize=(18, 6), facecolor=BG, sharey=True
        )
        for ax, model in zip(axes, models):
            plot_price_paths(
                ax, days_array, paths[model], MODEL_COLORS[model], model,
                starting_price,
            )
        # Focus on the bulk of outcomes rather than a few extreme paths
        axes[0].set_ylim(
            min(np.percentile(p, 0.1, axis=0).min() for p in paths.values()) * 0.98,
            max(np.percentile(p, 99.9, axis=0).max() for p in paths.values()) * 1.02,
        )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Final Price Distribution")
        fig, ax = plt.subplots(figsize=(14, 5), facecolor=BG)
        for model in models:
            sns.kdeplot(
                paths[model][:, -1], ax=ax, color=MODEL_COLORS[model],
                fill=True, alpha=0.15, linewidth=2, label=model,
            )
        ax.axvline(starting_price, color=GOLD, linestyle="--", label="Start Price")
        ax.set_xlim(
            min(np.percentile(p[:, -1], 0.1) for p in paths.values()),
            max(np.percentile(p[:, -1], 99.9) for p in paths.values()),
        )
        ax.set_xlabel("Final Price ($)", color="white")
        ax.set_ylabel("Density", color="white")
        ax.legend(facecolor=PANEL_BG, edgecolor=GRID, labelcolor="white")
        style_axis(ax)
        st.pyplot(fig)
        plt.close(fig)

    # ── 6. Full Risk Table
    st.subheader("Risk Details")
    st.dataframe(
        pd.DataFrame(
            {
                model: {
                    "VaR 95%": loss(m["var_95_loss"]),
                    "VaR 99%": loss(m["var_99_loss"]),
                    "Expected Shortfall 95%": loss(m["es_95_loss"]),
                    "Expected Shortfall 99%": loss(m["es_99_loss"]),
                    "Max drawdown, typical": f"{m['median_max_drawdown'] * 100:.1f}%",
                    "Max drawdown, worst 1 in 20": f"{m['worst_max_drawdown'] * 100:.1f}%",
                    "Chance of ending higher": f"{m['prob_profit']:.1f}%",
                    "Average gain when up": f"{m['avg_gain'] * 100:.1f}%",
                    "Average loss when down": f"{m['avg_loss'] * 100:.1f}%",
                }
                for model, m in metrics.items()
            }
        )
    )
    st.caption(
        "Losses are % of today's price over the whole period; a negative loss is a gain. "
        f"Historical Sharpe ratio: {metrics[models[0]]['sharpe_ratio_ante']:.2f} "
        "(5% risk-free rate). The forecasts assume the stock's past average return "
        "continues, which is the least reliable input. Educational use only, not "
        "investment advice."
    )
