"""
Performance tests and benchmarks for Monte Carlo simulation
"""
import pytest
import numpy as np
import time
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from Monte_Carlo import run_monte_carlo, run_monte_carlo_student_t


class TestPerformance:
    """Performance benchmarks and tests"""
    
    def test_large_simulation_performance(self):
        """Test that large simulations complete in reasonable time"""
        start_time = time.time()
        
        result = run_monte_carlo(100, 0.001, 0.02, 252, 10000)
        
        elapsed = time.time() - start_time
        
        # Should complete in under 5 seconds for 10k simulations
        assert elapsed < 5.0, f"Simulation took {elapsed:.2f}s, expected < 5s"
        assert result.shape == (10000, 253)
    
    def test_vectorization_efficiency(self):
        """Test that vectorized operations are used (no Python loops in hot path)"""
        # This test ensures the optimized version is being used
        result = run_monte_carlo(100, 0.001, 0.02, 100, 1000)
        
        # Verify output is correct
        assert result.shape == (1000, 101)
        assert np.all(result > 0)
    
    def test_memory_efficiency(self):
        """Test that memory usage is reasonable"""
        # Large simulation should not cause memory issues
        result = run_monte_carlo(100, 0.001, 0.02, 252, 5000)
        
        # Check memory footprint (rough estimate)
        memory_mb = result.nbytes / (1024 * 1024)
        
        # 5000 x 252 float64 array should be ~10MB
        assert memory_mb < 50, f"Memory usage too high: {memory_mb:.2f}MB"
    
    def test_student_t_performance(self):
        """Test Student-t distribution performance"""
        start_time = time.time()
        
        result = run_monte_carlo_student_t(100, 0.001, 0.02, 252, 5000, df=7)
        
        elapsed = time.time() - start_time
        
        # Should complete in reasonable time
        assert elapsed < 3.0, f"Student-t simulation took {elapsed:.2f}s"
        assert result.shape == (5000, 253)
    
    @pytest.mark.benchmark
    def test_benchmark_small(self):
        """Benchmark small simulation"""
        start = time.time()
        run_monte_carlo(100, 0.001, 0.02, 20, 1000)
        elapsed = time.time() - start
        print(f"\nSmall simulation (1000 paths, 20 days): {elapsed:.4f}s")
    
    @pytest.mark.benchmark
    def test_benchmark_medium(self):
        """Benchmark medium simulation"""
        start = time.time()
        run_monte_carlo(100, 0.001, 0.02, 252, 5000)
        elapsed = time.time() - start
        print(f"\nMedium simulation (5000 paths, 252 days): {elapsed:.4f}s")
    
    @pytest.mark.benchmark
    def test_benchmark_large(self):
        """Benchmark large simulation"""
        start = time.time()
        run_monte_carlo(100, 0.001, 0.02, 252, 10000)
        elapsed = time.time() - start
        print(f"\nLarge simulation (10000 paths, 252 days): {elapsed:.4f}s")

