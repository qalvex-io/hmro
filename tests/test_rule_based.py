import pytest
from optimizer.algorithms import RuleBasedOptimizer


class TestRuleBasedOptimizer:
    def test_init_default(self, optimizer):
        assert optimizer.cpu_upper == 80
        assert optimizer.cpu_lower == 20

    def test_init_custom(self, optimizer_custom):
        assert optimizer_custom.cpu_upper == 70
        assert optimizer_custom.cpu_lower == 30
        assert optimizer_custom.min_replicas == 2
        assert optimizer_custom.max_replicas == 8

    def test_scale_up_high_cpu(self, optimizer, sample_metrics):
        result = optimizer.decide(
            cpu_usage=sample_metrics["cpu_high"],
            memory_usage=sample_metrics["memory_normal"],
            current_replicas=2
        )
        assert result["action"] == "scale_up"
        assert result["replicas"] == 3
        assert result["reason"] == "high_cpu"

    def test_scale_up_high_memory(self, optimizer, sample_metrics):
        result = optimizer.decide(
            cpu_usage=sample_metrics["cpu_normal"],
            memory_usage=sample_metrics["memory_high"],
            current_replicas=2
        )
        assert result["action"] == "scale_up"
        assert result["replicas"] == 3
        assert result["reason"] == "high_memory"

    def test_scale_down_low_load(self, optimizer, sample_metrics):
        result = optimizer.decide(
            cpu_usage=sample_metrics["cpu_low"],
            memory_usage=sample_metrics["memory_low"],
            current_replicas=3
        )
        assert result["action"] == "scale_down"
        assert result["replicas"] == 2

    def test_no_scale_below_min(self, optimizer):
        result = optimizer.decide(cpu_usage=10, memory_usage=15, current_replicas=1)
        # At min replicas, can't scale down further
        assert result["replicas"] == 1

    def test_no_action_normal_load(self, optimizer, sample_metrics):
        result = optimizer.decide(
            cpu_usage=sample_metrics["cpu_normal"],
            memory_usage=sample_metrics["memory_normal"],
            current_replicas=2
        )
        assert result["action"] == "no_action"
        assert result["replicas"] == 2

    def test_no_action_cpu_none(self, optimizer):
        result = optimizer.decide(cpu_usage=None, memory_usage=50, current_replicas=2)
        assert result["action"] == "no_action"

    def test_max_replicas_limit(self, optimizer_custom):
        result = optimizer_custom.decide(cpu_usage=90, memory_usage=50, current_replicas=8)
        assert result["action"] == "no_action"
        assert result["reason"] == "at_max"

    def test_zero_replicas_scales_to_min(self, optimizer):
        result = optimizer.decide(cpu_usage=50, memory_usage=50, current_replicas=0)
        assert result["action"] == "scale_up"
        assert result["replicas"] == 1
        assert result["reason"] == "below_minimum"

    def test_below_min_replicas_scales_up(self, optimizer_custom):
        # optimizer_custom has min_replicas=2
        result = optimizer_custom.decide(cpu_usage=50, memory_usage=50, current_replicas=1)
        assert result["action"] == "scale_up"
        assert result["replicas"] == 2
        assert result["reason"] == "below_minimum"

    def test_decision_history_recorded(self, optimizer):
        optimizer.decide(cpu_usage=50, memory_usage=40, current_replicas=2)
        optimizer.decide(cpu_usage=85, memory_usage=40, current_replicas=2)
        history = optimizer.get_history()
        assert len(history) == 2
        assert history[0]["action"] == "no_action"
        assert history[1]["action"] == "scale_up"

    def test_history_includes_metrics(self, optimizer):
        optimizer.decide(cpu_usage=50.5, memory_usage=40.2, current_replicas=2)
        history = optimizer.get_history()
        assert history[0]["cpu_usage"] == 50.5
        assert history[0]["memory_usage"] == 40.2
