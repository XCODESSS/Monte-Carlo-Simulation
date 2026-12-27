"""
Comprehensive unit tests for Monte Carlo simulation functions
"""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from Monte_Carlo import (
    download_stock_data,
    calculate_statistics,
    run_monte_carlo,
    run_monte_carlo_student_t,
    calculate_metrics,
    TIMEFRAMES
)


class TestDownloadStockData:
    """Tests for download_stock_data function"""
    
    def test_empty_ticker_raises_error(self):
        """Test that empty ticker raises ValueError"""
        with pytest.raises(ValueError, match="Ticker cannot be empty"):
            download_stock_data("", "2020-01-01", "2021-01-01")
    
    def test_whitespace_ticker_raises_error(self):
        """Test that whitespace-only ticker raises ValueError"""
        with pytest.raises(ValueError, match="Ticker cannot be empty"):
            download_stock_data("   ", "2020-01-01", "2021-01-01")
    
    @patch('Monte_Carlo.yf.download')
    def test_download_success(self, mock_download):
        """Test successful data download"""
        mock_data = pd.DataFrame({
            'Close': [100, 101, 102, 103, 104]
        }, index=pd.date_range('2020-01-01', periods=5))
        mock_download.return_value = mock_data
        
        result = download_stock_data("AAPL", "2020-01-01", "2020-01-05")
        
        assert not result.empty
        assert len(result) == 5
        mock_download.assert_called_once()
    
    @patch('Monte_Carlo.yf.download')
    def test_multiindex_columns_handled(self, mock_download):
        """Test that MultiIndex columns are properly handled"""
        arrays = [['Close'], ['AAPL']]
        mock_data = pd.DataFrame(
            {'Close': [100, 101, 102]},
            index=pd.date_range('2020-01-01', periods=3)
        )
        mock_data.columns = pd.MultiIndex.from_arrays(arrays)
        mock_download.return_value = mock_data
        
        result = download_stock_data("AAPL", "2020-01-01", "2020-01-03")
        
        assert not isinstance(result.columns, pd.MultiIndex)


class TestCalculateStatistics:
    """Tests for calculate_statistics function"""
    
    def test_empty_data_raises_error(self):
        """Test that empty DataFrame raises ValueError"""
        empty_df = pd.DataFrame()
        with pytest.raises(ValueError, match="Insufficient data"):
            calculate_statistics(empty_df)
    
    def test_single_row_raises_error(self):
        """Test that single row raises ValueError"""
        single_row = pd.DataFrame({'Close': [100]})
        with pytest.raises(ValueError, match="Insufficient data"):
            calculate_statistics(single_row)
    
    def test_missing_close_column_raises_error(self):
        """Test that missing Close column raises ValueError"""
        df = pd.DataFrame({'Open': [100, 101, 102]})
        with pytest.raises(ValueError, match="must contain 'Close' column"):
            calculate_statistics(df)
    
    def test_valid_data_returns_correct_stats(self):
        """Test that valid data returns correct statistics"""
        # Create sample data with known returns
        prices = [100, 105, 110, 108, 112]
        df = pd.DataFrame({
            'Close': prices
        }, index=pd.date_range('2020-01-01', periods=len(prices)))
        
        stats = calculate_statistics(df)
        
        assert 'mu' in stats
        assert 'sigma' in stats
        assert 'starting_price' in stats
        assert stats['starting_price'] == 112.0
        assert stats['mu'] > 0  # Should be positive for upward trend
        assert stats['sigma'] > 0  # Volatility should be positive
    
    def test_zero_volatility_raises_error(self):
        """Test that zero volatility (constant price) raises error"""
        df = pd.DataFrame({
            'Close': [100, 100, 100, 100, 100]
        }, index=pd.date_range('2020-01-01', periods=5))
        
        with pytest.raises(ValueError, match="zero volatility"):
            calculate_statistics(df)
    
    def test_negative_price_raises_error(self):
        """Test that negative prices raise error"""
        df = pd.DataFrame({
            'Close': [100, 101, -50, 102]
        }, index=pd.date_range('2020-01-01', periods=4))
        
        with pytest.raises(ValueError, match="must be positive"):
            calculate_statistics(df)


class TestRunMonteCarlo:
    """Tests for run_monte_carlo function"""
    
    def test_invalid_starting_price(self):
        """Test that negative or zero starting price raises error"""
        with pytest.raises(ValueError, match="Starting price must be positive"):
            run_monte_carlo(-10, 0.001, 0.02, 10, 100)
        
        with pytest.raises(ValueError, match="Starting price must be positive"):
            run_monte_carlo(0, 0.001, 0.02, 10, 100)
    
    def test_invalid_num_days(self):
        """Test that zero or negative num_days raises error"""
        with pytest.raises(ValueError, match="must be positive"):
            run_monte_carlo(100, 0.001, 0.02, 0, 100)
        
        with pytest.raises(ValueError, match="must be positive"):
            run_monte_carlo(100, 0.001, 0.02, -5, 100)
    
    def test_invalid_num_simulations(self):
        """Test that zero or negative num_simulations raises error"""
        with pytest.raises(ValueError, match="must be positive"):
            run_monte_carlo(100, 0.001, 0.02, 10, 0)
    
    def test_student_t_invalid_df(self):
        """Test that Student-t with invalid df raises error"""
        with pytest.raises(ValueError, match="Student-t distribution requires df > 2"):
            run_monte_carlo(100, 0.001, 0.02, 10, 100, 
                          distribution="Student-t (Fat Tails)", df=2)
        
        with pytest.raises(ValueError, match="Student-t distribution requires df > 2"):
            run_monte_carlo(100, 0.001, 0.02, 10, 100, 
                          distribution="Student-t (Fat Tails)", df=None)
    
    def test_normal_distribution_output_shape(self):
        """Test that output has correct shape"""
        result = run_monte_carlo(100, 0.001, 0.02, 10, 100)
        
        assert result.shape == (100, 11)  # day 0 plus 10 days
        assert isinstance(result, np.ndarray)
    
    def test_all_paths_start_at_starting_price(self):
        """Test that all paths start at the starting price"""
        starting_price = 100
        result = run_monte_carlo(starting_price, 0.001, 0.02, 10, 100)
        
        assert np.allclose(result[:, 0], starting_price)
    
    def test_prices_always_positive(self):
        """Test that all prices remain positive (GBM property)"""
        result = run_monte_carlo(100, 0.001, 0.02, 100, 1000)
        
        assert np.all(result > 0)
    
    def test_student_t_distribution(self):
        """Test Student-t distribution works correctly"""
        result = run_monte_carlo(100, 0.001, 0.02, 10, 100,
                               distribution="Student-t (Fat Tails)", df=5)
        
        assert result.shape == (100, 11)  # day 0 plus 10 days
        assert np.all(result > 0)
        assert np.allclose(result[:, 0], 100)
    
    def test_deterministic_seed_reproducibility(self):
        """Test that results are reproducible with same seed"""
        np.random.seed(42)
        result1 = run_monte_carlo(100, 0.001, 0.02, 10, 100)
        
        np.random.seed(42)
        result2 = run_monte_carlo(100, 0.001, 0.02, 10, 100)
        
        np.testing.assert_array_equal(result1, result2)


class TestRunMonteCarloStudentT:
    """Tests for run_monte_carlo_student_t function"""
    
    def test_output_shape(self):
        """Test that output has correct shape"""
        result = run_monte_carlo_student_t(100, 0.001, 0.02, 10, 100, df=7)
        
        assert result.shape == (100, 11)  # day 0 plus 10 days
    
    def test_all_paths_start_at_starting_price(self):
        """Test that all paths start at starting price"""
        starting_price = 150
        result = run_monte_carlo_student_t(starting_price, 0.001, 0.02, 10, 100, df=7)
        
        assert np.allclose(result[:, 0], starting_price)
    
    def test_prices_always_positive(self):
        """Test that all prices remain positive"""
        result = run_monte_carlo_student_t(100, 0.001, 0.02, 100, 1000, df=7)
        
        assert np.all(result > 0)
    
    def test_different_df_values(self):
        """Test that different degrees of freedom work"""
        for df in [3, 5, 7, 10, 20]:
            result = run_monte_carlo_student_t(100, 0.001, 0.02, 10, 50, df=df)
            assert result.shape == (50, 11)
            assert np.all(result > 0)


class TestCalculateMetrics:
    """Tests for calculate_metrics function"""
    
    def test_metrics_structure(self):
        """Test that all expected metrics are returned"""
        # Create simple simulation data
        simulations = np.array([
            [100, 105, 110, 115],
            [100, 95, 90, 85],
            [100, 102, 104, 106]
        ])
        
        metrics = calculate_metrics(simulations, 100, 0.001, 0.02, 3)
        
        required_keys = [
            'mean_final_price', 'lower_bound', 'upper_bound',
            'var_95_loss', 'var_99_loss', 'es_95_loss', 'es_99_loss',
            'median_max_drawdown', 'sharpe_ratio_ante', 'sharpe_ratio_post',
            'prob_profit', 'prob_loss', 'avg_gain', 'avg_loss'
        ]
        
        for key in required_keys:
            assert key in metrics, f"Missing key: {key}"
    
    def test_mean_final_price_calculation(self):
        """Test that mean final price is calculated correctly"""
        simulations = np.array([
            [100, 110],
            [100, 90],
            [100, 100]
        ])
        
        metrics = calculate_metrics(simulations, 100, 0.001, 0.02, 1)
        
        expected_mean = (110 + 90 + 100) / 3
        assert abs(metrics['mean_final_price'] - expected_mean) < 0.01
    
    def test_confidence_intervals(self):
        """Test that confidence intervals are within bounds"""
        simulations = np.random.normal(100, 10, (1000, 10))
        simulations[:, 0] = 100  # Set starting price
        
        metrics = calculate_metrics(simulations, 100, 0.001, 0.02, 9)
        
        assert metrics['lower_bound'] < metrics['mean_final_price']
        assert metrics['upper_bound'] > metrics['mean_final_price']
        assert metrics['lower_bound'] < metrics['upper_bound']
    
    def test_var_calculation(self):
        """Test that VaR is non-negative"""
        simulations = np.random.normal(100, 10, (1000, 10))
        simulations[:, 0] = 100
        
        metrics = calculate_metrics(simulations, 100, 0.001, 0.02, 9)
        
        assert metrics['var_95_loss'] >= 0
        assert metrics['var_99_loss'] >= 0
    
    def test_probabilities_sum_approximately_100(self):
        """Test that prob_profit + prob_loss ≈ 100%"""
        simulations = np.random.normal(100, 10, (1000, 10))
        simulations[:, 0] = 100
        
        metrics = calculate_metrics(simulations, 100, 0.001, 0.02, 9)
        
        total_prob = metrics['prob_profit'] + metrics['prob_loss']
        assert abs(total_prob - 100.0) < 1.0  # Allow small floating point error
    
    def test_sharpe_ratio_zero_volatility(self):
        """Test Sharpe ratio when volatility is zero"""
        simulations = np.ones((100, 10)) * 100
        metrics = calculate_metrics(simulations, 100, 0.001, 0.0, 9)
        
        assert metrics['sharpe_ratio_ante'] == 0.0
        assert metrics['sharpe_ratio_post'] == 0.0
    
    def test_avg_gain_loss_calculation(self):
        """Test that avg_gain and avg_loss are calculated correctly"""
        # Create simulations with known outcomes
        simulations = np.array([
            [100, 120],  # +20% gain
            [100, 80],   # -20% loss
            [100, 110],  # +10% gain
            [100, 90]    # -10% loss
        ])
        
        metrics = calculate_metrics(simulations, 100, 0.001, 0.02, 1)
        
        # Check that gains and losses are calculated
        assert metrics['avg_gain'] > 0
        assert metrics['avg_loss'] < 0


class TestTimeframes:
    """Tests for TIMEFRAMES constant"""
    
    def test_timeframes_exist(self):
        """Test that TIMEFRAMES dictionary exists"""
        assert isinstance(TIMEFRAMES, dict)
        assert len(TIMEFRAMES) > 0
    
    def test_timeframes_positive_values(self):
        """Test that all timeframe values are positive"""
        for key, value in TIMEFRAMES.items():
            assert value > 0, f"Timeframe {key} has non-positive value: {value}"
    
    def test_common_timeframes_present(self):
        """Test that common timeframes are present"""
        expected_keys = ['1_week', '1_month', '1_year']
        for key in expected_keys:
            assert key in TIMEFRAMES, f"Missing timeframe: {key}"


class TestIntegration:
    """Integration tests for full workflow"""
    
    def test_full_workflow_with_mock_data(self):
        """Test complete workflow from data to metrics"""
        # Create mock data
        dates = pd.date_range('2020-01-01', periods=100)
        prices = 100 * (1 + np.random.randn(100).cumsum() * 0.01)
        data = pd.DataFrame({'Close': prices}, index=dates)
        
        # Calculate statistics
        stats = calculate_statistics(data)
        
        # Run simulation
        simulations = run_monte_carlo(
            stats['starting_price'],
            stats['mu'],
            stats['sigma'],
            10,
            100
        )
        
        # Calculate metrics
        metrics = calculate_metrics(
            simulations,
            stats['starting_price'],
            stats['mu'],
            stats['sigma'],
            10
        )
        
        # Verify all steps completed
        assert 'mu' in stats
        assert 'sigma' in stats
        assert simulations.shape == (100, 11)
        assert 'mean_final_price' in metrics
        assert metrics['mean_final_price'] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

