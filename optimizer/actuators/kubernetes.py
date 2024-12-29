import logging
from kubernetes import client, config

logger = logging.getLogger(__name__)


class KubernetesActuator:
    """Executes scaling decisions on Kubernetes deployments."""

    def __init__(self, namespace="default"):
        self.namespace = namespace
        try:
            config.load_incluster_config()
        except config.ConfigException:
            config.load_kube_config()
        self.apps_v1 = client.AppsV1Api()

    def deployment_exists(self, deployment_name):
        """Check if a deployment exists."""
        try:
            self.apps_v1.read_namespaced_deployment(
                name=deployment_name,
                namespace=self.namespace
            )
            return True
        except client.ApiException as e:
            if e.status == 404:
                return False
            raise

    def scale(self, deployment_name, replicas):
        """Scale a deployment to the specified number of replicas."""
        if not self.deployment_exists(deployment_name):
            logger.error(f"Deployment {deployment_name} not found in {self.namespace}")
            return False

        try:
            deployment = self.apps_v1.read_namespaced_deployment(
                name=deployment_name,
                namespace=self.namespace
            )
            current = deployment.spec.replicas
            if current == replicas:
                logger.info(f"{deployment_name} already at {replicas} replicas")
                return True

            deployment.spec.replicas = replicas
            self.apps_v1.patch_namespaced_deployment(
                name=deployment_name,
                namespace=self.namespace,
                body=deployment
            )
            logger.info(f"Scaled {deployment_name} from {current} to {replicas}")
            return True
        except client.ApiException as e:
            logger.error(f"Failed to scale {deployment_name}: {e}")
            return False

    def get_replicas(self, deployment_name):
        """Get current replica count for a deployment."""
        try:
            deployment = self.apps_v1.read_namespaced_deployment(
                name=deployment_name,
                namespace=self.namespace
            )
            return deployment.spec.replicas
        except client.ApiException as e:
            logger.error(f"Failed to get replicas for {deployment_name}: {e}")
            return None
