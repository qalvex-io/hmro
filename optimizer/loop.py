"""Main optimization loop."""

import logging
import time
from dataclasses import dataclass
from typing import Any

from .actuators import KubernetesActuator
from .algorithms import RuleBasedOptimizer
from .collectors import PrometheusCollector
from .config import (
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_CPU_LOWER,
    DEFAULT_CPU_UPPER,
    DEFAULT_LOOP_INTERVAL,
    DEFAULT_MEMORY_LOWER,
    DEFAULT_MEMORY_UPPER,
    DEFAULT_PROMETHEUS_URL,
    MAX_REPLICAS,
    MIN_REPLICAS,
)

logger = logging.getLogger(__name__)


@dataclass
class LoopState:
    """State of a single optimization cycle."""

    cpu: float = 0.0
    memory: float = 0.0
    replicas: int = 0
    decision: dict[str, Any] | None = None


class OptimizationLoop:
    """Main optimization loop implementing collect-decide-act cycle."""

    def __init__(
        self,
        deployment_name: str,
        namespace: str = "default",
        interval: int = DEFAULT_LOOP_INTERVAL,
        cooldown: int = DEFAULT_COOLDOWN_SECONDS,
        simulation: bool = False,
        prometheus_url: str = DEFAULT_PROMETHEUS_URL,
        cpu_upper: int = DEFAULT_CPU_UPPER,
        cpu_lower: int = DEFAULT_CPU_LOWER,
        memory_upper: int = DEFAULT_MEMORY_UPPER,
        memory_lower: int = DEFAULT_MEMORY_LOWER,
        min_replicas: int = MIN_REPLICAS,
        max_replicas: int = MAX_REPLICAS,
    ):
        self.deployment_name = deployment_name
        self.namespace = namespace
        self.interval = interval
        self.cooldown = cooldown
        self.simulation = simulation

        self.collector = PrometheusCollector(url=prometheus_url)
        self.algorithm = RuleBasedOptimizer(
            cpu_upper=cpu_upper,
            cpu_lower=cpu_lower,
            mem_upper=memory_upper,
            mem_lower=memory_lower,
            min_replicas=min_replicas,
            max_replicas=max_replicas,
        )
        self.actuator = KubernetesActuator(namespace=namespace)

        self._running = False
        self._state = LoopState()
        self._last_scale_time: float = 0.0

    @property
    def state(self) -> LoopState:
        """Get current loop state."""
        return self._state

    def run_once(self) -> dict[str, Any]:
        """Run a single optimization cycle."""
        self._state = LoopState()

        # Collect
        cpu = self.collector.get_cpu_usage()
        memory = self.collector.get_memory_usage()
        self._state.replicas = self.actuator.get_replicas(self.deployment_name) or 0

        # Handle missing metrics gracefully
        if cpu is None or memory is None:
            logger.warning("Metrics unavailable, skipping optimization cycle")
            self._state.decision = {"action": "no_action", "replicas": self._state.replicas}
            return self._state.decision

        self._state.cpu = cpu
        self._state.memory = memory

        logger.info(
            f"Metrics: CPU={self._state.cpu:.1f}%, "
            f"Memory={self._state.memory:.1f}%, Replicas={self._state.replicas}"
        )

        # Decide
        self._state.decision = self.algorithm.decide(
            self._state.cpu,
            self._state.memory,
            self._state.replicas,
        )

        # Act (with cooldown check)
        if self._state.decision["action"] != "no_action":
            elapsed = time.time() - self._last_scale_time
            if elapsed < self.cooldown:
                logger.debug(f"In cooldown, {self.cooldown - elapsed:.0f}s remaining")
            else:
                new_replicas = self._state.decision["replicas"]
                if self.simulation:
                    logger.info(
                        f"[SIM] Would scale {self.deployment_name}: "
                        f"{self._state.decision['action']} -> {new_replicas}"
                    )
                else:
                    logger.info(
                        f"Scaling {self.deployment_name}: "
                        f"{self._state.decision['action']} -> {new_replicas} replicas"
                    )
                    self.actuator.scale(self.deployment_name, new_replicas)
                self._last_scale_time = time.time()

        return self._state.decision

    def run(self) -> None:
        """Run the optimization loop continuously."""
        mode = "[SIMULATION] " if self.simulation else ""
        logger.info(f"{mode}Starting optimization loop for {self.deployment_name}")
        self._running = True
        while self._running:
            try:
                self.run_once()
            except Exception as e:
                logger.error(f"Error in optimization loop: {e}")
            time.sleep(self.interval)

    def stop(self) -> None:
        """Stop the optimization loop."""
        self._running = False
