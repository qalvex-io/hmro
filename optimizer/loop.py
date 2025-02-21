import logging
import time

from .actuators import KubernetesActuator
from .algorithms import RuleBasedOptimizer
from .collectors import PrometheusCollector
from .config import DEFAULT_LOOP_INTERVAL

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class OptimizationLoop:
    """Main optimization loop that ties collector, algorithm and actuator."""

    def __init__(self, deployment_name: str, interval: int = DEFAULT_LOOP_INTERVAL):
        self.deployment_name = deployment_name
        self.interval = interval
        self.collector = PrometheusCollector()
        self.algorithm = RuleBasedOptimizer()
        self.actuator = KubernetesActuator()

    def run_once(self) -> None:
        """Run a single optimization cycle."""
        cpu = self.collector.get_cpu_usage()
        memory = self.collector.get_memory_usage()
        replicas = self.actuator.get_replicas(self.deployment_name)

        if replicas is None:
            logger.error(f"Could not get replicas for {self.deployment_name}")
            return

        logger.info(f"Metrics: CPU={cpu}%, Memory={memory}%, Replicas={replicas}")

        decision = self.algorithm.decide(cpu, memory, replicas)

        if decision["action"] != "no_action":
            logger.info(f"Scaling: {decision['action']} -> {decision['replicas']}")
            self.actuator.scale(self.deployment_name, decision["replicas"])

    def run(self) -> None:
        """Run the optimization loop continuously."""
        logger.info(f"Starting optimization loop for {self.deployment_name}")
        while True:
            try:
                self.run_once()
            except Exception as e:
                logger.error(f"Error in optimization loop: {e}")
            time.sleep(self.interval)


if __name__ == "__main__":
    loop = OptimizationLoop("test-microservice")
    loop.run()
