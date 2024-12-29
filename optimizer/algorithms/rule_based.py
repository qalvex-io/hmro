import logging

logger = logging.getLogger(__name__)


class RuleBasedOptimizer:
    """Simple threshold-based optimizer.

    Scale up when:
      - CPU > 80% OR memory > 85%
    Scale down when:
      - CPU < 20% AND memory < 25%
    """

    def __init__(self, cpu_upper=80, cpu_lower=20, mem_upper=85, mem_lower=25):
        self.cpu_upper = cpu_upper
        self.cpu_lower = cpu_lower
        self.mem_upper = mem_upper
        self.mem_lower = mem_lower

    def decide(self, cpu_usage, memory_usage, current_replicas):
        """Make scaling decision based on CPU and memory usage."""
        if cpu_usage is None:
            logger.warning("CPU usage is None, no action")
            return {"action": "no_action", "replicas": current_replicas}

        # Scale up if either CPU or memory is high
        if cpu_usage > self.cpu_upper:
            new_replicas = current_replicas + 1
            logger.info(f"CPU {cpu_usage}% > {self.cpu_upper}%, scaling up to {new_replicas}")
            return {"action": "scale_up", "replicas": new_replicas, "reason": "high_cpu"}

        if memory_usage is not None and memory_usage > self.mem_upper:
            new_replicas = current_replicas + 1
            logger.info(f"Memory {memory_usage}% > {self.mem_upper}%, scaling up to {new_replicas}")
            return {"action": "scale_up", "replicas": new_replicas, "reason": "high_memory"}

        # Scale down only if both CPU and memory are low
        if cpu_usage < self.cpu_lower:
            if memory_usage is None or memory_usage < self.mem_lower:
                new_replicas = max(1, current_replicas - 1)
                logger.info(f"CPU {cpu_usage}% < {self.cpu_lower}%, scaling down to {new_replicas}")
                return {"action": "scale_down", "replicas": new_replicas, "reason": "low_load"}

        return {"action": "no_action", "replicas": current_replicas}
