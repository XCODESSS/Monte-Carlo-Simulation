# Testing Guide

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

This will install pytest and pytest-cov along with other dependencies.

### 2. Run All Tests
```bash
pytest
```

### 3. Run Tests with Coverage
```bash
pytest --cov=Monte_Carlo --cov-report=html
```

Then open `htmlcov/index.html` in your browser to see the coverage report.

### 4. Run Specific Tests
```bash
# Run a specific test file
pytest tests/test_monte_carlo.py

# Run a specific test class
pytest tests/test_monte_carlo.py::TestRunMonteCarlo

# Run a specific test
pytest tests/test_monte_carlo.py::TestRunMonteCarlo::test_normal_distribution_output_shape
```

### 5. Run Performance Benchmarks
```bash
pytest tests/test_performance.py -v
```

## Test Structure

```
tests/
├── __init__.py          # Package initialization
├── conftest.py          # Shared fixtures and configuration
├── test_monte_carlo.py  # Core function tests
├── test_models.py       # Drift, Student-t and GARCH recover known answers
├── test_backtest.py     # Backtest engine and calibration statistics
├── test_pages.py        # Both website pages load and run
└── test_performance.py  # Performance benchmarks
```

## What's Tested

### Unit Tests
- ✅ Data download and validation
- ✅ Statistics calculation
- ✅ Monte Carlo simulation (Normal & Student-t)
- ✅ Metrics calculation
- ✅ Error handling and edge cases
- ✅ Integration workflow

### Performance Tests
- ✅ Large simulation benchmarks
- ✅ Memory efficiency
- ✅ Execution time validation

## Expected Results

After running tests, you should see:
- ✅ All tests passing
- ✅ ~85-90% code coverage
- ✅ Performance benchmarks showing < 1 second for 10,000 simulations

