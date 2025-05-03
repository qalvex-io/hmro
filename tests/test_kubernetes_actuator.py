"""Tests for Kubernetes actuator."""

from unittest.mock import Mock, patch

import pytest

from optimizer.actuators import KubernetesActuator


def _setup_mock_config(mock_config):
    """Configure mock to simulate out-of-cluster environment."""
    mock_config.ConfigException = Exception
    mock_config.load_incluster_config.side_effect = Exception()


@pytest.fixture
def mock_k8s():
    """Mock Kubernetes client and config."""
    with (
        patch("optimizer.actuators.kubernetes.config") as mock_config,
        patch("optimizer.actuators.kubernetes.client") as mock_client,
    ):
        _setup_mock_config(mock_config)
        yield mock_client, mock_config


class TestKubernetesActuator:
    """Test Kubernetes deployment actuator."""

    def test_init_default_namespace(self, mock_k8s):
        actuator = KubernetesActuator()
        assert actuator.namespace == "hmro"

    def test_init_custom_namespace(self, mock_k8s):
        actuator = KubernetesActuator(namespace="test-ns")
        assert actuator.namespace == "test-ns"

    def test_deployment_exists_true(self, mock_k8s):
        actuator = KubernetesActuator()
        actuator.apps_v1.read_namespaced_deployment.return_value = Mock()

        assert actuator.deployment_exists("test-deployment") is True

    def test_deployment_exists_false(self, mock_k8s):
        mock_client, _ = mock_k8s

        class FakeApiException(Exception):
            pass

        mock_client.ApiException = FakeApiException
        actuator = KubernetesActuator()

        api_exception = FakeApiException()
        api_exception.status = 404
        actuator.apps_v1.read_namespaced_deployment.side_effect = api_exception

        assert actuator.deployment_exists("nonexistent") is False

    def test_get_replicas(self, mock_k8s):
        actuator = KubernetesActuator()

        mock_deployment = Mock()
        mock_deployment.spec.replicas = 3
        actuator.apps_v1.read_namespaced_deployment.return_value = mock_deployment

        assert actuator.get_replicas("test-deployment") == 3
