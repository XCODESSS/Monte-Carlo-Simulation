import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import binomtest, chi2
from typing import Dict, List, Optional, Union

def _validate_dataframe(df: pd.DataFrame, required_cols: List[str], context: str = "") -> None:
    """Validate that DataFrame contains required columns."""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{context}: Missing required columns: {missing}. "
                        f"Available columns: {list(df.columns)}")

def classify_volatility_regime(sigma_annual: float) -> str:
    """
    Classify market volatility regime based on annualized volatility.
    
    Args:
        sigma_annual: Annualized volatility as percentage (e.g., 20.0 for 20%)
    
    Returns:
        String: 'Low' (<15%), 'Medium' (15-30%), or 'High' (>30%)
    """
    if sigma_annual < 15:
        return 'Low'
    elif sigma_annual < 30:
        return 'Medium'
    else:
        return 'High'

def calculate_directional_accuracy(df_results: pd.DataFrame, 
                                   num_days: Optional[int] = None,
                                   mu_col: str = 'mu') -> Dict[str, Union[float, int]]:
    """
    Calculate percentage of correct up/down predictions.
    
    Uses the drift (mu) to calculate predicted median price if available,
    otherwise falls back to using the midpoint of confidence intervals.
    
    Args:
        df_results: DataFrame with 'Starting Price', 'Actual Price', and bounds
        num_days: Forecast horizon in days (required if using mu_col)
        mu_col: Column name for drift parameter (if available)
    
    Returns:
        dict with directional accuracy metrics
    """
    df = df_results.copy()
    
    # Check required columns
    _validate_dataframe(df, ['Starting Price', 'Actual Price', 'Upper Bound', 'Lower Bound'], 
                       "calculate_directional_accuracy")
    
    # Calculate predicted direction
    if mu_col in df.columns and num_days is not None:
        # Use proper GBM median: S0 * exp(mu * T)
        predicted_price = df['Starting Price'] * np.exp(df[mu_col] * num_days)
        df['predicted_direction'] = np.sign(predicted_price - df['Starting Price'])
    else:
        # Fallback: use midpoint of confidence interval
        midpoint = (df['Upper Bound'] + df['Lower Bound']) / 2
        df['predicted_direction'] = np.sign(midpoint - df['Starting Price'])
    
    # Actual direction
    df['actual_direction'] = np.sign(df['Actual Price'] - df['Starting Price'])
    
    # Calculate metrics
    correct = (df['predicted_direction'] == df['actual_direction']).sum()
    total = len(df)
    
    upward_correct = ((df['predicted_direction'] > 0) & (df['actual_direction'] > 0)).sum()
    upward_total = (df['actual_direction'] > 0).sum()
    
    downward_correct = ((df['predicted_direction'] < 0) & (df['actual_direction'] < 0)).sum()
    downward_total = (df['actual_direction'] < 0).sum()
    
    return {
        'overall_accuracy': correct / total if total > 0 else 0,
        'upward_accuracy': upward_correct / upward_total if upward_total > 0 else 0,
        'downward_accuracy': downward_correct / downward_total if downward_total > 0 else 0,
        'total_tests': total,
        'method': 'gbm_median' if mu_col in df.columns else 'midpoint_fallback'
    }

def calculate_calibration_metrics(df_results: pd.DataFrame, 
                                  confidence_level: float = 0.9) -> Dict:
    """
    Calculate comprehensive calibration metrics for backtesting results.
    
    Args:
        df_results: DataFrame with validation results including 'Within Bounds', 
                   'Lower Bound', 'Upper Bound', 'Starting Price', 'Actual Price',
                   and optionally 'mu' and 'Volatility'
        confidence_level: Expected confidence level (default 0.9 for 90%)
    
    Returns:
        dict with calibration statistics including hit rate, regime analysis, 
        worst misses, and statistical significance tests
    """
    # Filter valid results
    df = df_results[df_results['Actual Price'].notna()].copy()
    
    if len(df) == 0:
        return {
            'overall_hit_rate': 0,
            'regime_analysis': {},
            'worst_misses': [],
            'margin_of_error': 0,
            'p_value': 1.0,
            'num_hits': 0,
            'confidence_level': confidence_level,
            'total_tests': 0,
            'error': 'No valid results with actual prices'
        }
    
    # Validate required columns exist
    _validate_dataframe(df, ['Within Bounds', 'Lower Bound', 'Upper Bound', 
                            'Starting Price', 'Actual Price'], 
                       "calculate_calibration_metrics")
    
    # Basic hit rate
    hit_rate = (df['Within Bounds'].sum() / len(df)) * 100
    
    # Regime-based analysis (if volatility available)
    regime_stats = {}
    if 'Volatility' in df.columns:
        df['Volatility Regime'] = df['Volatility'].apply(classify_volatility_regime)
        
        for regime in ['Low', 'Medium', 'High']:
            regime_df = df[df['Volatility Regime'] == regime]
            if len(regime_df) > 0:
                regime_hit_rate = (regime_df['Within Bounds'].sum() / len(regime_df)) * 100
                
                # Calculate average miss magnitude
                misses = regime_df[~regime_df['Within Bounds']]
                if len(misses) > 0:
                    miss_magnitude = abs(
                        (misses['Actual Price'] - misses['Starting Price']) / misses['Starting Price']
                    ).mean() * 100
                else:
                    miss_magnitude = 0.0
                
                regime_stats[regime] = {
                    'hit_rate': regime_hit_rate,
                    'count': len(regime_df),
                    'avg_miss_magnitude': miss_magnitude
                }
    
    # Distance from bounds analysis
    df['Distance to Lower'] = (df['Actual Price'] - df['Lower Bound']) / df['Starting Price'] * 100
    df['Distance to Upper'] = (df['Upper Bound'] - df['Actual Price']) / df['Starting Price'] * 100
    
    # Identify failure cases (worst misses)
    df['Miss Magnitude'] = 0.0
    misses = df[~df['Within Bounds']].copy()
    
    if len(misses) > 0:
        below_lower = misses[misses['Actual Price'] < misses['Lower Bound']]
        above_upper = misses[misses['Actual Price'] > misses['Upper Bound']]
        
        if len(below_lower) > 0:
            df.loc[below_lower.index, 'Miss Magnitude'] = (
                (below_lower['Lower Bound'] - below_lower['Actual Price']) / below_lower['Starting Price'] * 100
            )
        
        if len(above_upper) > 0:
            df.loc[above_upper.index, 'Miss Magnitude'] = (
                (above_upper['Actual Price'] - above_upper['Upper Bound']) / above_upper['Starting Price'] * 100
            )
    

    worst_misses_cols = ['Actual Price', 'Lower Bound', 'Upper Bound', 'Miss Magnitude']
    if 'Test Date' in df.columns:
        worst_misses_cols.insert(0, 'Test Date') 
    if 'Volatility' in df.columns:
        worst_misses_cols.append('Volatility')

    worst_misses = df.nlargest(min(5, len(df)), 'Miss Magnitude')[worst_misses_cols].to_dict('records') if len(df) > 0 else []
    
    # Statistical significance
    n = len(df)
    num_hits = df['Within Bounds'].sum()
    margin_of_error = 1.96 * np.sqrt(confidence_level * (1 - confidence_level) / n) * 100 if n > 0 else 0
    p_value = binomtest(int(num_hits), n, confidence_level, alternative='two-sided').pvalue if n > 0 else 1.0
    
    return {
        'overall_hit_rate': hit_rate,
        'regime_analysis': regime_stats,
        'worst_misses': worst_misses,
        'margin_of_error': margin_of_error,
        'p_value': p_value,
        'total_tests': n,
        'num_hits': int(num_hits),
        'confidence_level': confidence_level
    }

def identify_failure_patterns(df_results: pd.DataFrame, 
                             threshold: float = 0.15) -> Dict:
    """
    Identify common patterns in validation failures.
    
    Args:
        df_results: DataFrame with validation results
        threshold: Miss threshold as decimal (0.15 = 15% miss)
    
    Returns:
        dict with failure pattern analysis
    """
    _validate_dataframe(df_results, ['Within Bounds', 'Actual Price', 'Lower Bound', 
                                    'Upper Bound', 'Starting Price'], 
                       "identify_failure_patterns")
    
    misses = df_results[~df_results['Within Bounds']].copy()
    
    if len(misses) == 0:
        return {'major_failures': 0, 'total_misses': 0, 'patterns': [], 'failure_rate': 0,
                'avg_miss_magnitude': 0}
    
    # Calculate miss severity
    misses['Miss Magnitude'] = 0.0
    below_lower = misses[misses['Actual Price'] < misses['Lower Bound']]
    above_upper = misses[misses['Actual Price'] > misses['Upper Bound']]
    
    if len(below_lower) > 0:
        misses.loc[below_lower.index, 'Miss Magnitude'] = (
            (below_lower['Lower Bound'] - below_lower['Actual Price']) / below_lower['Starting Price']
        ).abs()
    
    if len(above_upper) > 0:
        misses.loc[above_upper.index, 'Miss Magnitude'] = (
            (above_upper['Actual Price'] - above_upper['Upper Bound']) / above_upper['Starting Price']
        ).abs()
    
    major_failures = misses[misses['Miss Magnitude'] > threshold]
    
    patterns = []
    if len(major_failures) > 0:
        if 'Volatility' in major_failures.columns:
            avg_vol = major_failures['Volatility'].mean()
            patterns.append(f"Major failures occur at {avg_vol:.1f}% avg volatility")
        
        downside_skew = (major_failures['Actual Price'] < major_failures['Lower Bound']).sum()
        if downside_skew > len(major_failures) / 2:
            patterns.append("Failures skewed toward downside (crashes)")
        elif downside_skew < len(major_failures) / 2:
            patterns.append("Failures skewed toward upside (unexpected rallies)")
    
    return {
        'major_failures': len(major_failures),
        'total_misses': len(misses),
        'patterns': patterns,
        'failure_rate': len(major_failures) / len(df_results) * 100 if len(df_results) > 0 else 0,
        'avg_miss_magnitude': misses['Miss Magnitude'].mean() if len(misses) > 0 else 0
    }

def calculate_rolling_coverage(
    df_results: pd.DataFrame, window_fraction=0.3, min_window_size=5
) -> Dict:
    """
    Calculate rolling CI coverage to detect calibration drift over time.

    A stable model should maintain ~90% coverage across all windows.
    Large drops indicate periods where the model's assumptions broke down
    (e.g., regime changes, volatility spikes).

    Args:
    df_results: DataFrame with 'Within Bounds', 'Actual Price', and 'Test Date'
    window_fraction: Fraction of total tests for window size (default 0.3)
    min_window_size: Minimum window size floor (default 5)
    s
    Returns:
        dict with rolling coverage series, summary stats, worst/best
        periods
    """
    df= df_results[df_results['Actual Price'].notna()].copy()

    window_size = max(min_window_size, int(len(df) * window_fraction))

    if len(df) < window_size:
        return{
            "rolling_coverage": pd.Series(dtype = float),
            "dates": pd.Series(dtype = str),
            "mean_coverage": 0.0,
            "std_coverage": 0.0,
            "min_coverage": 0.0,
            "max_coverage": 0.0,
            "worst_period": None,
            "best_period": None,
            "window_size": window_size,
            "sufficient_data": False 
        }
    df = df.sort_values('Test Date').reset_index(drop = True)

    rolling_hits = (
        df['Within Bounds']
        .rolling(window=window_size, min_periods=window_size)
        .mean()
        * 100
    )

    valid_rolling = rolling_hits.dropna()

    if len(valid_rolling) == 0:
        return{
            "rolling_coverage": pd.Series(dtype = float),
            "dates": df['Test Date'],
            "mean_coverage": 0.0,
            "std_coverage": 0.0,
            "min_coverage": 0.0,
            "max_coverage": 0.0,
            "worst_period": None,
            "best_period": None,
            "window_size": window_size,
            "sufficient_data": False

        }
    worst_idx = valid_rolling.idxmin()
    best_idx = valid_rolling.idxmax()

    def _period_info(idx):
        start_i = max(0, idx - window_size + 1)
        return {
            "start_date": df.iloc[start_i]['Test Date'],
            "end_date": df.iloc[idx]['Test Date'],
            "coverage": float(valid_rolling.loc[idx])
        }
    return {
        "rolling_coverage": valid_rolling,
        "dates": df['Test Date'],
        "mean_coverage": float(valid_rolling.mean()),
        "std_coverage": float(valid_rolling.std()),
        "min_coverage": float(valid_rolling.min()),
        "max_coverage": float(valid_rolling.max()),
        "worst_period": _period_info(worst_idx),
        "best_period": _period_info(best_idx),
        "window_size": window_size,
        "sufficient_data": True
    }

def kupiec_test(violations: np.ndarray, expected_rate: float) -> dict:
    """
    Kupiec's unconditional coverage test: is the violation rate as expected?

    Args:
        violations: boolean array where True = violation (e.g. loss beyond VaR)
        expected_rate: Violation rate of a correct model (0.05 for 95% VaR)

    Returns:
        dict with violation count, observed rate, test statistic and p-value
    """
    v = np.asarray(violations, dtype=int)
    n = len(v)
    if n == 0:
        return {'violations': 0, 'rate': 0.0, 'statistic': 0.0, 'p_value': 1.0}

    hits = int(v.sum())
    rate = hits / n
    # xlogy treats 0 * log(0) as 0, so zero violations needs no special case
    statistic = 2 * (
        xlogy(hits, rate) + xlogy(n - hits, 1 - rate)
        - xlogy(hits, expected_rate) - xlogy(n - hits, 1 - expected_rate)
    )
    statistic = max(0.0, float(statistic))
    return {
        'violations': hits,
        'rate': rate,
        'statistic': statistic,
        'p_value': float(chi2.sf(statistic, 1)),
    }


def christoffersen_test(violations: np.ndarray, expected_rate: float = 0.1) -> dict:
    """
    Christoffersen's conditional coverage test.
    Tests both unconditional coverage AND independence of violations.

    Args:
        violations: boolean array in time order where True = CI miss
        expected_rate: Violation rate of a correct model (0.1 for a 90% CI)

    Returns:
        dict with 'independence_p_value' (do misses cluster?) and the joint
        'statistic' and 'p_value' (right rate and no clustering)
    """
    v = np.asarray(violations, dtype=int)
    if len(v) < 2:
        return {'statistic': 0.0, 'p_value': 1.0,
                'independence_p_value': 1.0, 'independent': True}

    before, after = v[:-1], v[1:]
    n00 = np.sum((before == 0) & (after == 0))
    n01 = np.sum((before == 0) & (after == 1))
    n10 = np.sum((before == 1) & (after == 0))
    n11 = np.sum((before == 1) & (after == 1))

    p01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
    p11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    p = (n01 + n11) / (len(v) - 1)

    lr_independence = 2 * (
        xlogy(n00, 1 - p01) + xlogy(n01, p01)
        + xlogy(n10, 1 - p11) + xlogy(n11, p11)
        - xlogy(n00 + n10, 1 - p) - xlogy(n01 + n11, p)
    )
    lr_independence = max(0.0, float(lr_independence))
    statistic = lr_independence + kupiec_test(v, expected_rate)['statistic']
    independence_p_value = float(chi2.sf(lr_independence, 1))

    return {
        'statistic': statistic,
        'p_value': float(chi2.sf(statistic, 2)),
        'independence_p_value': independence_p_value,
        'independent': independence_p_value > 0.05,
    }


def interval_score(df_results: pd.DataFrame, confidence_level: float = 0.9) -> float:
    """
    Mean interval (Winkler) score as % of starting price. Lower is better.

    Interval width plus a penalty for each miss, so a model cannot win simply
    by making its intervals wider.
    """
    lower, upper = df_results['Lower Bound'], df_results['Upper Bound']
    actual = df_results['Actual Price']
    penalty = 2 / (1 - confidence_level)
    score = (
        (upper - lower)
        + penalty * (lower - actual).clip(lower=0)
        + penalty * (actual - upper).clip(lower=0)
    )
    return float((score / df_results['Starting Price']).mean() * 100)
