import logging

logger = logging.getLogger(__name__)


class RuleBasedOptimizer:
    """Simple threshold-based optimizer.

    Scale up when CPU > 80%.
    Scale down when CPU < 20%.
    """

    def __init__(self, cpu_upper=80, cpu_lower=20):
        self.cpu_upper = cpu_upper
        self.cpu_lower = cpu_lower

    def decide(self, cpu_usage, current_replicas):
        """Make scaling decision based on CPU usage."""
        if cpu_usage is None:
            logger.warning("CPU usage is None, no action")
            return {"action": "no_action", "replicas": current_replicas}

        if cpu_usage > self.cpu_upper:
            new_replicas = current_replicas + 1
            logger.info(f"CPU {cpu_usage}% > {self.cpu_upper}%, scaling up to {new_replicas}")
            return {"action": "scale_up", "replicas": new_replicas, "reason": "high_cpu"}

        if cpu_usage < self.cpu_lower:
            new_replicas = max(1, current_replicas - 1)
            logger.info(f"CPU {cpu_usage}% < {self.cpu_lower}%, scaling down to {new_replicas}")
            return {"action": "scale_down", "replicas": new_replicas, "reason": "low_load"}

        return {"action": "no_action", "replicas": current_replicas}
