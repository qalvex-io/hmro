"""Tests for statistical analysis functions."""

import numpy as np
import pytest

from experiments.stats import (
    ComparisonResult,
    compare_methods,
    confidence_interval,
    format_with_ci,
    format_with_std,
)


class TestConfidenceInterval:
    def test_basic(self):
        data = [10, 12, 11, 13, 10, 11, 12]
        low, high = confidence_interval(data)
        mean = np.mean(data)

        assert low < mean < high
        assert low > 9
        assert high < 14

    def test_single_value(self):
        low, high = confidence_interval([5.0])
        assert low == high == 5.0

    def test_empty_returns_zero(self):
        low, high = confidence_interval([])
        assert low == high == 0.0

    def test_higher_confidence_wider_interval(self):
        data = [10, 12, 11, 13, 10, 11, 12, 9, 14, 11]

        low_95, high_95 = confidence_interval(data, confidence=0.95)
        low_99, high_99 = confidence_interval(data, confidence=0.99)

        width_95 = high_95 - low_95
        width_99 = high_99 - low_99

        assert width_99 > width_95


class TestCompareMethods:
    def test_significant_difference(self):
        baseline = [10, 11, 12, 10, 11, 12, 10, 11]
        method = [15, 16, 17, 15, 16, 17, 15, 16]

        result = compare_methods(baseline, method)

        assert isinstance(result, ComparisonResult)
        assert result.p_value < 0.05
        assert result.significant is True
        assert result.mean_diff > 4

    def test_no_significant_difference(self):
        np.random.seed(42)
        baseline = np.random.normal(10, 1, 20).tolist()
        method = np.random.normal(10, 1, 20).tolist()

        result = compare_methods(baseline, method)

        assert result.significant is False
        assert abs(result.mean_diff) < 1

    def test_different_lengths_raises(self):
        with pytest.raises(ValueError):
            compare_methods([1, 2, 3], [1, 2])


class TestFormatting:
    def test_format_with_std(self):
        values = [10, 10, 10, 10]
        result = format_with_std(values)
        assert result == "10.00 ± 0.00"

    def test_format_with_std_precision(self):
        values = [10.123, 10.456, 10.789]
        result = format_with_std(values, precision=1)
        assert "±" in result
        assert "10." in result

    def test_format_with_ci(self):
        values = [10, 11, 12, 10, 11]
        result = format_with_ci(values)
        assert "[" in result
        assert "]" in result
        assert "10." in result or "11." in result
