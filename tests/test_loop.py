"""Tests for optimization loop."""

from unittest.mock import MagicMock, patch

from optimizer.loop import OptimizationLoop


class TestOptimizationLoop:
    @patch("optimizer.loop.KubernetesActuator")
    @patch("optimizer.loop.PrometheusCollector")
    def test_init(self, mock_collector_cls, mock_actuator_cls):
        loop = OptimizationLoop("test-deploy", namespace="test-ns")

        assert loop.deployment_name == "test-deploy"
        assert loop.namespace == "test-ns"

    @patch("optimizer.loop.KubernetesActuator")
    @patch("optimizer.loop.PrometheusCollector")
    def test_run_once(self, mock_collector_cls, mock_actuator_cls):
        mock_collector = MagicMock()
        mock_collector.get_cpu_usage.return_value = 50.0
        mock_collector.get_memory_usage.return_value = 40.0
        mock_collector_cls.return_value = mock_collector

        mock_actuator = MagicMock()
        mock_actuator.get_replicas.return_value = 2
        mock_actuator_cls.return_value = mock_actuator

        loop = OptimizationLoop("test-deploy")
        result = loop.run_once()

        assert loop.state.cpu == 50.0
        assert loop.state.memory == 40.0
        assert result["action"] == "no_action"

    @patch("optimizer.loop.KubernetesActuator")
    @patch("optimizer.loop.PrometheusCollector")
    def test_simulation_mode(self, mock_collector_cls, mock_actuator_cls):
        mock_collector = MagicMock()
        mock_collector.get_cpu_usage.return_value = 90.0
        mock_collector.get_memory_usage.return_value = 40.0
        mock_collector_cls.return_value = mock_collector

        mock_actuator = MagicMock()
        mock_actuator.get_replicas.return_value = 2
        mock_actuator_cls.return_value = mock_actuator

        loop = OptimizationLoop("test-deploy", simulation=True)
        result = loop.run_once()

        assert result["action"] == "scale_up"
        mock_actuator.scale.assert_not_called()
