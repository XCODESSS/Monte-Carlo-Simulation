"""
Pytest configuration and fixtures
"""
import pytest
import numpy as np


@pytest.fixture
def sample_stock_data():
    """Fixture providing sample stock data for testing"""
    import pandas as pd
    
    dates = pd.date_range('2020-01-01', periods=100)
    # Generate realistic price data with trend and volatility
    returns = np.random.normal(0.001, 0.02, 100)
    prices = 100 * np.exp(np.cumsum(returns))
    
    data = pd.DataFrame({
        'Close': prices
    }, index=dates)
    
    return data


@pytest.fixture
def sample_statistics():
    """Fixture providing sample statistics for testing"""
    return {
        'mu': 0.001,
        'sigma': 0.02,
        'starting_price': 100.0
    }


@pytest.fixture(autouse=True)
def set_random_seed():
    """Set random seed for reproducible tests"""
    np.random.seed(42)
    yield
    # Reset seed after test
    np.random.seed(None)

