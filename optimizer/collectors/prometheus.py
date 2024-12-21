import requests
import logging

logger = logging.getLogger(__name__)


class PrometheusCollector:
    """Collects metrics from Prometheus."""

    def __init__(self, url="http://localhost:9090"):
        self.url = url
        self.api_url = f"{url}/api/v1/query"

    def collect(self, query):
        """Execute a PromQL query and return results."""
        try:
            response = requests.get(self.api_url, params={"query": query})
            response.raise_for_status()
            data = response.json()
            if data["status"] == "success":
                return data["data"]["result"]
            return []
        except requests.RequestException as e:
            logger.error(f"Prometheus query failed: {e}")
            return []
