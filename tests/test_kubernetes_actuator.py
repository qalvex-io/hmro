import pytest
from unittest.mock import Mock, patch, MagicMock
from optimizer.actuators import KubernetesActuator


class TestKubernetesActuator:
    @patch('optimizer.actuators.kubernetes.config')
    @patch('optimizer.actuators.kubernetes.client')
    def test_init_default_namespace(self, mock_client, mock_config):
        mock_config.ConfigException = Exception
        mock_config.load_incluster_config.side_effect = Exception()
        actuator = KubernetesActuator()
        assert actuator.namespace == "hmro"

    @patch('optimizer.actuators.kubernetes.config')
    @patch('optimizer.actuators.kubernetes.client')
    def test_init_custom_namespace(self, mock_client, mock_config):
        mock_config.ConfigException = Exception
        mock_config.load_incluster_config.side_effect = Exception()
        actuator = KubernetesActuator(namespace="test-ns")
        assert actuator.namespace == "test-ns"

    @patch('optimizer.actuators.kubernetes.config')
    @patch('optimizer.actuators.kubernetes.client')
    def test_deployment_exists_true(self, mock_client, mock_config):
        mock_config.ConfigException = Exception
        mock_config.load_incluster_config.side_effect = Exception()
        actuator = KubernetesActuator()
        actuator.apps_v1.read_namespaced_deployment.return_value = Mock()

        assert actuator.deployment_exists("test-deployment") is True

    @patch('optimizer.actuators.kubernetes.config')
    @patch('optimizer.actuators.kubernetes.client')
    def test_deployment_exists_false(self, mock_client, mock_config):
        mock_config.ConfigException = Exception
        mock_config.load_incluster_config.side_effect = Exception()

        # Create a real exception class for ApiException
        class FakeApiException(Exception):
            pass

        mock_client.ApiException = FakeApiException
        actuator = KubernetesActuator()

        api_exception = FakeApiException()
        api_exception.status = 404
        actuator.apps_v1.read_namespaced_deployment.side_effect = api_exception

        assert actuator.deployment_exists("nonexistent") is False

    @patch('optimizer.actuators.kubernetes.config')
    @patch('optimizer.actuators.kubernetes.client')
    def test_get_replicas(self, mock_client, mock_config):
        mock_config.ConfigException = Exception
        mock_config.load_incluster_config.side_effect = Exception()
        actuator = KubernetesActuator()

        mock_deployment = Mock()
        mock_deployment.spec.replicas = 3
        actuator.apps_v1.read_namespaced_deployment.return_value = mock_deployment

        assert actuator.get_replicas("test-deployment") == 3
