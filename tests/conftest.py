"""Pytest fixtures for HMRO tests."""

import pytest
from unittest.mock import Mock, MagicMock

from optimizer.collectors import PrometheusCollector
from optimizer.algorithms import RuleBasedOptimizer
from optimizer.actuators import KubernetesActuator


@pytest.fixture
def mock_prometheus_response():
    """Standard Prometheus API response structure."""
    return {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [
                {"metric": {}, "value": [1704931200, "45.5"]}
            ]
        }
    }


@pytest.fixture
def collector():
    """PrometheusCollector with default settings."""
    return PrometheusCollector(url="http://localhost:9090")


@pytest.fixture
def optimizer():
    """RuleBasedOptimizer with default thresholds."""
    return RuleBasedOptimizer()


@pytest.fixture
def optimizer_custom():
    """RuleBasedOptimizer with custom thresholds for testing."""
    return RuleBasedOptimizer(
        cpu_upper=70,
        cpu_lower=30,
        mem_upper=75,
        mem_lower=25,
        min_replicas=2,
        max_replicas=8
    )


@pytest.fixture
def mock_k8s_client():
    """Mock Kubernetes client for actuator tests."""
    mock_client = MagicMock()
    mock_apps_v1 = MagicMock()
    mock_client.AppsV1Api.return_value = mock_apps_v1
    return mock_client, mock_apps_v1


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
