"""Tests for multi-deployment runner."""

from unittest.mock import MagicMock, patch

from optimizer.runner import DeploymentConfig, MultiDeploymentRunner


class TestMultiDeploymentRunner:
    @patch("optimizer.runner.OptimizationLoop")
    def test_add_deployment(self, mock_loop_cls):
        runner = MultiDeploymentRunner()
        config = DeploymentConfig(name="test-deploy", namespace="test-ns")

        runner.add_deployment(config)

        assert len(runner._loops) == 1
        assert len(runner._configs) == 1

    @patch("optimizer.runner.OptimizationLoop")
    def test_run_once(self, mock_loop_cls):
        mock_loop = MagicMock()
        mock_loop.run_once.return_value = {"action": "no_action"}
        mock_loop_cls.return_value = mock_loop

        runner = MultiDeploymentRunner()
        runner.add_deployment(DeploymentConfig(name="deploy-1"))
        runner.add_deployment(DeploymentConfig(name="deploy-2"))

        results = runner.run_once()

        assert len(results) == 2
        assert mock_loop.run_once.call_count == 2

    @patch("optimizer.runner.OptimizationLoop")
    def test_run_once_parallel(self, mock_loop_cls):
        mock_loop = MagicMock()
        mock_loop.run_once.return_value = {"action": "scale_up"}
        mock_loop_cls.return_value = mock_loop

        runner = MultiDeploymentRunner(parallel=True)
        runner.add_deployment(DeploymentConfig(name="deploy-1"))
        runner.add_deployment(DeploymentConfig(name="deploy-2"))

        results = runner.run_once()

        assert len(results) == 2
