"""
Model Validation Dashboard
Backtests the Monte Carlo models on historical data to check their calibration.
"""


# IMPORTS

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from Monte_Carlo import MIN_GARCH_RETURNS, MODELS, TIMEFRAMES, download_stock_data
from Calibration import (
    calculate_calibration_metrics,
    calculate_directional_accuracy,
    calculate_rolling_coverage,
    christoffersen_test,
    identify_failure_patterns,
    interval_score,
    kupiec_test,
)
from backtest import run_backtest
from logger_config import setup_logger


logger = setup_logger(__name__)

MODEL_COLORS = {"Normal": "#4A90E2", "Student-t": "#E74C3C", "GARCH": "#2ECC71"}

# STYLING

plt.rcParams["figure.facecolor"] = "#0e1117"
plt.rcParams["axes.facecolor"] = "#0e1117"
plt.rcParams["savefig.facecolor"] = "#0e1117"
plt.rcParams["text.color"] = "white"
plt.rcParams["axes.labelcolor"] = "white"
plt.rcParams["xtick.color"] = "white"
plt.rcParams["ytick.color"] = "white"
plt.rcParams["axes.edgecolor"] = "#2d2d2d"
plt.rcParams["grid.color"] = "#2d2d2d"
sns.set_style(
    "darkgrid",
    {"axes.facecolor": "#0e1117", "figure.facecolor": "#0e1117"},
)


# HELPER FUNCTIONS


def render_regime_table(regime_analysis):
    """Display coverage by volatility regime"""
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Regime": regime,
                    "Coverage": f"{s['hit_rate']:.1f}%",
                    "Tests": s["count"],
                    "Avg Move When Missed": f"{s['avg_miss_magnitude']:.1f}%",
                }
                for regime, s in regime_analysis.items()
            ]
        ),
        hide_index=True,
    )


def render_rolling_coverage(rolling):
    """Display how stable coverage is over time"""
    if not rolling["sufficient_data"]:
        st.info("Not enough tests for rolling coverage (need at least 5)")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean Coverage", f"{rolling['mean_coverage']:.1f}%")
    c2.metric(
        "Worst Period",
        f"{rolling['min_coverage']:.1f}%",
        delta=f"{rolling['min_coverage'] - 90:.1f}%",
    )
    c3.metric(
        "Stability (±σ)", f"{rolling['std_coverage']:.1f}%", help="Lower is more stable"
    )
    worst = rolling["worst_period"]
    st.caption(
        f"Rolling window: {rolling['window_size']} tests. "
        f"Worst period: {worst['start_date']} to {worst['end_date']}"
    )


def render_directional_accuracy(dir_accuracy):
    """Display directional accuracy metrics"""
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            "Overall Direction",
            f"{dir_accuracy['overall_accuracy']*100:.1f}%",
            help="% of times we correctly predicted up vs down",
        )
    with c2:
        st.metric(
            "Upward Moves",
            f"{dir_accuracy['upward_accuracy']*100:.1f}%",
            help="Accuracy when stock went up",
        )
    with c3:
        st.metric(
            "Downward Moves",
            f"{dir_accuracy['downward_accuracy']*100:.1f}%",
            help="Accuracy when stock went down",
        )


def render_failure_analysis(failure_patterns, n_valid):
    """Display failure case analysis"""
    ca, cb = st.columns(2)
    with ca:
        st.metric(
            "Major Failures (>15% miss)",
            int(failure_patterns["major_failures"]),
            delta=f"{failure_patterns['failure_rate']:.1f}% of all tests",
        )
    with cb:
        st.metric(
            "Total Misses",
            int(failure_patterns["total_misses"]),
            delta=f"{failure_patterns['total_misses']/n_valid*100:.1f}% of tests",
        )
    if failure_patterns["patterns"]:
        st.write("**Failure Patterns:**")
        for p in failure_patterns["patterns"]:
            st.write(f"- {p}")


def render_worst_misses(worst_misses):
    """Display worst prediction misses table"""
    if not worst_misses:
        return
    worst_df = pd.DataFrame(worst_misses)
    worst_df["Actual Price"] = worst_df["Actual Price"].apply(
        lambda x: f"${x:.2f}"
    )
    worst_df["Lower Bound"] = worst_df["Lower Bound"].apply(
        lambda x: f"${x:.2f}"
    )
    worst_df["Upper Bound"] = worst_df["Upper Bound"].apply(
        lambda x: f"${x:.2f}"
    )
    worst_df["Miss Magnitude"] = worst_df["Miss Magnitude"].apply(
        lambda x: f"{x:.1f}%"
    )
    worst_df["Volatility"] = worst_df["Volatility"].apply(
        lambda x: f"{x:.1f}%"
    )
    st.dataframe(worst_df, hide_index=True)
    st.caption("*These represent the most significant prediction errors*")


def style_validation_ax(ax):
    """Apply consistent dark styling to a matplotlib axes"""
    ax.set_facecolor("#0e1117")
    ax.grid(True, alpha=0.3, color="#2d2d2d")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#2d2d2d")


def plot_validation_subplot(ax, dates, df, lower_col, upper_col, within_col, color, title):
    """Plot one validation subplot (bounds + hits/misses)"""
    style_validation_ax(ax)
    ax.fill_between(
        dates,
        df[lower_col],
        df[upper_col],
        alpha=0.3,
        color=color,
        label="90% Confidence Interval",
        zorder=1,
    )
    ax.plot(
        dates, df[lower_col], color=color, linestyle="--",
        linewidth=2, alpha=0.8, label="Bounds", zorder=2,
    )
    ax.plot(
        dates, df[upper_col], color=color, linestyle="--",
        linewidth=2, alpha=0.8, zorder=2,
    )
    hits = df[df[within_col] == True]
    misses = df[df[within_col] == False]
    if len(hits) > 0:
        ax.scatter(
            pd.to_datetime(hits["Test Date"]),
            hits["Actual Price"],
            color="#27AE60", s=80, zorder=5,
            label="Within range",
            marker="o", edgecolors="white", linewidths=1.5, alpha=0.8,
        )
    if len(misses) > 0:
        ax.scatter(
            pd.to_datetime(misses["Test Date"]),
            misses["Actual Price"],
            color="#E74C3C", s=120, zorder=6,
            label="Outside range",
            marker="X", edgecolors="white", linewidths=2, alpha=0.9,
        )
    ax.set_title(
        title, fontsize=14, fontweight="bold", pad=15, color="white"
    )
    ax.legend(
        loc="upper left", fontsize=9, facecolor="#1e1e1e",
        edgecolor="#2d2d2d", framealpha=0.95, labelcolor="white",
    )


def summarise_models(results):
    """One row of headline statistics per model"""
    rows = []
    for model, df in results.items():
        misses = ~df["Within Bounds"]
        var_test = kupiec_test(df["VaR Breach"], 0.05)
        clusters = christoffersen_test(misses, 0.1)
        rows.append(
            {
                "Model": model,
                "Interval Score": interval_score(df),
                "Coverage %": df["Within Bounds"].mean() * 100,
                "Coverage p": kupiec_test(misses, 0.1)["p_value"],
                "Clustering p": clusters["independence_p_value"],
                "VaR Breaches %": var_test["rate"] * 100,
                "VaR p": var_test["p_value"],
                "Avg Width %": (
                    (df["Upper Bound"] - df["Lower Bound"]) / df["Starting Price"]
                ).mean() * 100,
            }
        )
    return pd.DataFrame(rows)


def render_model_details(model, df, num_days):
    """Charts and diagnostics for one model"""
    fig, ax = plt.subplots(figsize=(14, 6), facecolor="#0e1117")
    plot_validation_subplot(
        ax, pd.to_datetime(df["Test Date"]), df,
        "Lower Bound", "Upper Bound", "Within Bounds",
        MODEL_COLORS[model], f"{model}: forecast range vs actual price",
    )
    ax.set_xlabel("Forecast made on", color="white")
    ax.set_ylabel("Price", color="white")
    st.pyplot(fig)
    plt.close(fig)

    calibration = calculate_calibration_metrics(df)

    st.write("**Coverage by volatility regime**")
    render_regime_table(calibration["regime_analysis"])

    st.write("**Coverage over time**")
    render_rolling_coverage(calculate_rolling_coverage(df))

    st.write("**Directional accuracy**")
    st.caption(
        "Not a sign of skill: the models only extend the past average return, so for "
        "a rising stock they always say 'up' and score however often it rose."
    )
    render_directional_accuracy(calculate_directional_accuracy(df, num_days))

    st.write("**Misses**")
    render_failure_analysis(identify_failure_patterns(df), len(df))
    render_worst_misses(
        [m for m in calibration["worst_misses"] if m["Miss Magnitude"] > 0]
    )

    with st.expander("All forecasts"):
        st.dataframe(df.drop(columns=["mu"]), hide_index=True)


# PAGE HEADER & USER INPUTS


st.title("📊 Model Validation Dashboard")
st.write(
    "Replays history: at each past date the models see only earlier prices, "
    "forecast a 90% range, and are scored on what actually happened."
)

st.subheader("Configuration")
col1, col2 = st.columns(2)

with col1:
    ticker = st.text_input("Stock Ticker", value="AAPL")
    timeframe = st.selectbox(
        "Forecast Timeframe",
        list(TIMEFRAMES.keys()),
        index=list(TIMEFRAMES).index("1_month"),
        format_func=lambda name: name.replace("_", " "),
    )
    models = st.multiselect("Models", MODELS, default=MODELS)
    num_backtests = st.slider(
        "Maximum Number of Backtests", min_value=30, max_value=500, value=100, step=10
    )
    df_param = None
    if "Student-t" in models and not st.checkbox(
        "Fit Student-t tails from the data",
        value=True,
        help="Re-estimates the degrees of freedom at every test date",
    ):
        df_param = st.slider(
            "Degrees of Freedom", min_value=3, max_value=30, value=7,
            help="Lower values = fatter tails (more extreme events)",
        )

with col2:
    historical_start = st.date_input(
        "Historical Data Start", value=pd.Timestamp("2005-01-01"),
        min_value=pd.Timestamp("1970-01-01"),
    )
    backtest_end = st.date_input("Historical Data End", value="today")
    lookback_days = None
    if st.checkbox(
        "Use Rolling Window", value=True,
        help="Fit on recent prices only, instead of everything available",
    ):
        lookback_days = st.number_input(
            "Lookback Period (Trading Days)",
            min_value=MIN_GARCH_RETURNS + 1, max_value=252 * 8, value=1000, step=10,
            help="GARCH needs a few years of data to estimate volatility reliably",
        )

if historical_start >= backtest_end:
    st.error("❌ Historical Data Start must be before Historical Data End")
    st.stop()
if not models:
    st.error("❌ Pick at least one model")
    st.stop()


# BACKTEST EXECUTION


if st.button("Run Backtest", type="primary"):
    num_days = TIMEFRAMES[timeframe]

    try:
        data = download_stock_data(
            ticker,
            historical_start.strftime("%Y-%m-%d"),
            backtest_end.strftime("%Y-%m-%d"),
        )
    except Exception as e:
        logger.exception("Download failed")
        st.error(f"❌ Error downloading data: {e}")
        st.stop()
    if data.empty:
        st.error(f"❌ No data found for ticker '{ticker}'. Please check the symbol.")
        st.stop()

    progress = st.progress(0.0, text="Running backtests...")
    try:
        results = run_backtest(
            data, num_days, num_backtests, models,
            lookback_days=lookback_days, df=df_param,
            on_progress=lambda done, total: progress.progress(
                done / total, text=f"Backtest {done} of {total}"
            ),
        )
    except ValueError as e:
        progress.empty()
        logger.exception("Backtest failed")
        st.error(f"❌ {e}")
        st.stop()
    progress.empty()

    num_tests = len(results[models[0]])
    if num_tests == 0:
        st.error(
            "❌ Not enough price history. Use an earlier start date, a shorter "
            "lookback or a shorter timeframe."
        )
        st.stop()

    # RESULTS

    summary = summarise_models(results)
    st.write("---")
    st.subheader("Which model forecast best?")
    st.caption(f"{num_tests} forecasts per model, with no overlapping windows")

    if num_tests < 30:
        st.warning(
            f"⚠️ Only {num_tests} independent {timeframe.replace('_', ' ')} windows "
            "fit in this history. Treat these results as anecdotal: the tests "
            "below can't detect a bad model with so few."
        )

    best = summary.loc[summary["Interval Score"].idxmin()]
    for column, (_, row) in zip(st.columns(len(summary)), summary.iterrows()):
        column.metric(
            f"{row['Model']} coverage",
            f"{row['Coverage %']:.1f}%",
            delta=f"{row['Coverage %'] - 90:+.1f} pts vs 90% target",
            delta_color="off",
        )
    if len(summary) > 1:
        st.info(
            f"**{best['Model']}** has the best (lowest) interval score. "
            "Small gaps between models can be chance."
        )

    st.dataframe(
        summary,
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(
                format="%.3f" if column.endswith(" p") else "%.1f"
            )
            for column in summary.columns if column != "Model"
        },
    )
    with st.expander("How to read this table"):
        st.markdown(
            """
- **Interval Score**: average range width plus a penalty for each miss, as % of price.
  Lower is better. Wider ranges alone can't win.
- **Coverage %**: how often the actual price landed in the 90% range. The target is 90%;
  higher means the ranges are too wide.
- **Coverage p** (Kupiec): below 0.05 means coverage is off by more than chance explains.
- **Clustering p** (Christoffersen): below 0.05 means misses are not independent,
  usually because they bunch together in turbulent periods.
- **VaR Breaches %**: how often losses exceeded the 95% Value at Risk. The target is 5%.
- **VaR p** (Kupiec): below 0.05 means the VaR is unreliable.

A p-value above 0.05 means no problem was detected. It doesn't prove the model is right.
"""
        )

    for tab, (model, df) in zip(st.tabs(list(results)), results.items()):
        with tab:
            render_model_details(model, df, num_days)
