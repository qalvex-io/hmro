"""Statistical analysis functions for experiments."""

from typing import NamedTuple

import numpy as np
from scipy import stats


class ComparisonResult(NamedTuple):
    """Result of statistical comparison between two methods."""

    mean_diff: float
    p_value: float
    significant: bool  # True if p < alpha
    ci_low: float
    ci_high: float


def confidence_interval(
    data: list[float] | np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Calculate confidence interval for data.

    Returns (lower_bound, upper_bound).
    """
    arr = np.array(data)
    n = len(arr)
    if n < 2:
        # Can't calculate CI with less than 2 points
        mean = float(arr[0]) if n == 1 else 0.0
        return (mean, mean)

    mean = np.mean(arr)
    sem = stats.sem(arr)  # standard error of mean
    h = sem * stats.t.ppf((1 + confidence) / 2, n - 1)

    return (float(mean - h), float(mean + h))


def compare_methods(
    baseline: list[float] | np.ndarray,
    method: list[float] | np.ndarray,
    confidence: float = 0.95,
) -> ComparisonResult:
    """Compare two methods using paired t-test.

    Returns comparison result with p-value and confidence interval.
    """
    baseline_arr = np.array(baseline)
    method_arr = np.array(method)

    if len(baseline_arr) != len(method_arr):
        raise ValueError("Arrays must have same length for paired test")

    # Paired t-test (we only need p-value, not t-statistic)
    _, p_value = stats.ttest_rel(baseline_arr, method_arr)

    # Mean difference
    diff = method_arr - baseline_arr
    mean_diff = float(np.mean(diff))

    # CI for the difference
    ci_low, ci_high = confidence_interval(diff, confidence)

    return ComparisonResult(
        mean_diff=mean_diff,
        p_value=float(p_value),
        significant=bool(p_value < (1 - confidence)),
        ci_low=ci_low,
        ci_high=ci_high,
    )


def format_with_std(values: list[float] | np.ndarray, precision: int = 2) -> str:
    """Format values as 'mean ± std'."""
    arr = np.array(values)
    mean = np.mean(arr)
    std = np.std(arr, ddof=1)  # sample std, not population
    return f"{mean:.{precision}f} ± {std:.{precision}f}"


def format_with_ci(
    values: list[float] | np.ndarray,
    confidence: float = 0.95,
    precision: int = 2,
) -> str:
    """Format values as 'mean [CI_low, CI_high]'."""
    arr = np.array(values)
    mean = np.mean(arr)
    ci_low, ci_high = confidence_interval(arr, confidence)
    # TODO: maybe add percentage indicator like "95% CI"?
    return f"{mean:.{precision}f} [{ci_low:.{precision}f}, {ci_high:.{precision}f}]"
