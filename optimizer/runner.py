"""Multi-deployment runner for optimization loops."""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .config import DEFAULT_LOOP_INTERVAL
from .loop import OptimizationLoop

logger = logging.getLogger(__name__)


@dataclass
class DeploymentConfig:
    """Configuration for a single deployment."""

    name: str
    namespace: str = "default"
    interval: int = DEFAULT_LOOP_INTERVAL


class MultiDeploymentRunner:
    """Runs optimization loops for multiple deployments."""

    def __init__(self, parallel: bool = False):
        self._loops: list[OptimizationLoop] = []
        self._configs: list[DeploymentConfig] = []
        self._parallel = parallel

    def add_deployment(self, config: DeploymentConfig) -> None:
        """Add a deployment to optimize."""
        self._configs.append(config)
        loop = OptimizationLoop(
            deployment_name=config.name,
            namespace=config.namespace,
            interval=config.interval,
        )
        self._loops.append(loop)
        logger.info(f"Added deployment: {config.name}")

    def run_once(self) -> list[dict]:
        """Run one optimization cycle for all deployments."""
        if self._parallel and len(self._loops) > 1:
            with ThreadPoolExecutor(max_workers=len(self._loops)) as executor:
                results = list(executor.map(lambda loop: loop.run_once(), self._loops))
        else:
            results = [loop.run_once() for loop in self._loops]
        return results

    def stop(self) -> None:
        """Stop all optimization loops."""
        for loop in self._loops:
            loop.stop()
