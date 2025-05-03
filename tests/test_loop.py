"""Tests for optimization loop."""

from unittest.mock import MagicMock, patch

import pytest

from optimizer.loop import OptimizationLoop
from tests.helpers import assert_no_action, assert_scale_up


@pytest.fixture
def mock_loop_deps():
    """Mock collector and actuator for loop tests."""
    with (
        patch("optimizer.loop.PrometheusCollector") as mock_collector_cls,
        patch("optimizer.loop.KubernetesActuator") as mock_actuator_cls,
    ):
        collector = MagicMock()
        actuator = MagicMock()
        mock_collector_cls.return_value = collector
        mock_actuator_cls.return_value = actuator
        yield collector, actuator


class TestOptimizationLoop:
    def test_init(self, mock_loop_deps):
        loop = OptimizationLoop("test-deploy", namespace="test-ns")

        assert loop.deployment_name == "test-deploy"
        assert loop.namespace == "test-ns"

    def test_run_once(self, mock_loop_deps):
        collector, actuator = mock_loop_deps
        collector.get_cpu_usage.return_value = 50.0
        collector.get_memory_usage.return_value = 40.0
        actuator.get_replicas.return_value = 2

        loop = OptimizationLoop("test-deploy")
        result = loop.run_once()

        assert loop.state.cpu == 50.0
        assert loop.state.memory == 40.0
        assert_no_action(result)

    def test_simulation_mode(self, mock_loop_deps):
        collector, actuator = mock_loop_deps
        collector.get_cpu_usage.return_value = 90.0
        collector.get_memory_usage.return_value = 40.0
        actuator.get_replicas.return_value = 2

        loop = OptimizationLoop("test-deploy", simulation=True)
        result = loop.run_once()

        assert_scale_up(result, 3)
        actuator.scale.assert_not_called()
