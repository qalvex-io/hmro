"""Pytest fixtures for HMRO tests."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from optimizer.algorithms import RuleBasedOptimizer
from optimizer.collectors import PrometheusCollector
from optimizer.predictors.base import BasePredictor
from tests.factories import make_prometheus_response, make_spike_series, make_time_series

# =============================================================================
# Constants
# =============================================================================

DEFAULT_PREDICTION = 50.0
DEFAULT_CPU_UPPER = 80.0
DEFAULT_CPU_LOWER = 20.0
DEFAULT_REPLICAS = 2


# =============================================================================
# Mock Classes
# =============================================================================


class MockPredictor(BasePredictor):
    """Mock predictor for testing."""

    def __init__(self, value: float = DEFAULT_PREDICTION):
        self.value = value
        self.fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.value)


class MockStaticPredictor:
    """Mock static predictor without BasePredictor inheritance."""

    def __init__(self, value: float = DEFAULT_PREDICTION):
        self.value = value

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.value)


# =============================================================================
# Prometheus Fixtures
# =============================================================================


@pytest.fixture
def mock_prometheus_response():
    """Standard Prometheus API response structure."""
    return make_prometheus_response()


@pytest.fixture
def collector():
    """PrometheusCollector with default settings."""
    return PrometheusCollector(url="http://localhost:9090")


# =============================================================================
# Optimizer Fixtures
# =============================================================================


@pytest.fixture
def optimizer():
    """RuleBasedOptimizer with default thresholds."""
    return RuleBasedOptimizer()


@pytest.fixture
def optimizer_custom():
    """RuleBasedOptimizer with custom thresholds."""
    return RuleBasedOptimizer(
        cpu_upper=70, cpu_lower=30, mem_upper=75, mem_lower=25, min_replicas=2, max_replicas=8
    )


# =============================================================================
# Kubernetes Fixtures
# =============================================================================


@pytest.fixture
def mock_k8s_client():
    """Mock Kubernetes client for actuator tests."""
    mock_client = MagicMock()
    mock_apps_v1 = MagicMock()
    mock_client.AppsV1Api.return_value = mock_apps_v1
    return mock_client, mock_apps_v1


# =============================================================================
# Metrics Fixtures
# =============================================================================


@pytest.fixture
def sample_metrics():
    """Sample metrics data for testing."""
    return {
        "cpu_low": 15.0,
        "cpu_normal": 50.0,
        "cpu_high": 85.0,
        "memory_low": 20.0,
        "memory_normal": 45.0,
        "memory_high": 90.0,
    }


# =============================================================================
# Predictor Fixtures
# =============================================================================


@pytest.fixture
def mock_predictor():
    """Mock predictor returning default value."""
    return MockPredictor()


@pytest.fixture
def mock_predictor_high():
    """Mock predictor returning high CPU value."""
    return MockPredictor(value=85.0)


@pytest.fixture
def mock_predictor_low():
    """Mock predictor returning low CPU value."""
    return MockPredictor(value=15.0)


# =============================================================================
# Time Series Fixtures
# =============================================================================


@pytest.fixture
def linear_series():
    """Linear increasing time series."""
    return make_time_series(length=20, base=10.0, trend=2.0)


@pytest.fixture
def stable_series():
    """Stable time series with small noise."""
    return make_time_series(length=20, base=50.0)


@pytest.fixture
def spiky_series():
    """Time series with a spike."""
    return make_spike_series(length=20, base=50.0, spike_value=90.0, spike_position=-5)
