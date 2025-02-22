import logging
from typing import Any

import requests

from optimizer.config import (
    DEFAULT_CPU_LIMIT,
    DEFAULT_MEMORY_LIMIT_MB,
    DEFAULT_PROMETHEUS_URL,
    DEFAULT_TIMEOUT,
)

logger = logging.getLogger(__name__)


def _clamp_percentage(value: float) -> float:
    """Clamp value to 0-100 range."""
    return max(0.0, min(value, 100.0))


class PrometheusCollector:
    """Collects metrics from Prometheus.

    Uses process_* metrics exported by prometheus_client.
    Returns CPU and memory usage as percentages (0-100).

    Attributes:
        url: Prometheus server URL.
        timeout: Request timeout in seconds.
        cpu_limit: CPU limit in cores for percentage calculation.
        memory_limit_bytes: Memory limit in bytes.
    """

    def __init__(
        self,
        url: str = DEFAULT_PROMETHEUS_URL,
        cpu_limit: float = DEFAULT_CPU_LIMIT,
        memory_limit_mb: int = DEFAULT_MEMORY_LIMIT_MB,
        timeout: int = DEFAULT_TIMEOUT
    ):
        self.url = url
        self.api_url = f"{url}/api/v1/query"
        self.cpu_limit = cpu_limit
        self.memory_limit_bytes = memory_limit_mb * 1024 * 1024
        self.timeout = timeout

    def collect(self, query: str) -> list[Any]:
        """Execute a PromQL query and return results."""
        try:
            response = requests.get(
                self.api_url,
                params={"query": query},
                timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()
            if data["status"] == "success":
                results = data["data"]["result"]
                if not results:
                    logger.debug(f"Empty result for query: {query}")
                return results
            logger.warning(f"Query returned status: {data['status']}")
            return []
        except requests.Timeout:
            logger.error(f"Prometheus query timed out after {self.timeout}s")
            return []
        except requests.RequestException as e:
            logger.error(f"Prometheus query failed: {e}")
            return []

    def get_cpu_usage(self, job: str = "microservice") -> float | None:
        """Get CPU usage as percentage (0-100).

        Uses process_cpu_seconds_total from prometheus_client.
        """
        query = f'rate(process_cpu_seconds_total{{job="{job}"}}[5m])'
        result = self.collect(query)
        if result:
            cpu_cores = float(result[0]["value"][1])
            percentage = (cpu_cores / self.cpu_limit) * 100
            return _clamp_percentage(percentage)
        return None

    def get_memory_usage(self, job: str = "microservice") -> float | None:
        """Get memory usage as percentage (0-100).

        Uses process_resident_memory_bytes from prometheus_client.
        """
        query = f'process_resident_memory_bytes{{job="{job}"}}'
        result = self.collect(query)
        if result:
            memory_bytes = float(result[0]["value"][1])
            percentage = (memory_bytes / self.memory_limit_bytes) * 100
            return _clamp_percentage(percentage)
        return None
