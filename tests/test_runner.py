"""Tests for multi-deployment runner."""

from unittest.mock import MagicMock, patch

import pytest

from optimizer.runner import DeploymentConfig, MultiDeploymentRunner


@pytest.fixture
def mock_loop():
    """Mock OptimizationLoop for runner tests."""
    with patch("optimizer.runner.OptimizationLoop") as mock_cls:
        loop = MagicMock()
        mock_cls.return_value = loop
        yield loop


class TestMultiDeploymentRunner:
    def test_add_deployment(self, mock_loop):
        runner = MultiDeploymentRunner()
        config = DeploymentConfig(name="test-deploy", namespace="test-ns")

        runner.add_deployment(config)

        assert len(runner._loops) == 1
        assert len(runner._configs) == 1

    def test_run_once(self, mock_loop):
        mock_loop.run_once.return_value = {"action": "no_action"}

        runner = MultiDeploymentRunner()
        runner.add_deployment(DeploymentConfig(name="deploy-1"))
        runner.add_deployment(DeploymentConfig(name="deploy-2"))

        results = runner.run_once()

        assert len(results) == 2
        assert mock_loop.run_once.call_count == 2

    def test_run_once_parallel(self, mock_loop):
        mock_loop.run_once.return_value = {"action": "scale_up"}

        runner = MultiDeploymentRunner(parallel=True)
        runner.add_deployment(DeploymentConfig(name="deploy-1"))
        runner.add_deployment(DeploymentConfig(name="deploy-2"))

        results = runner.run_once()

        assert len(results) == 2
