import pytest
from optimizer.algorithms import RuleBasedOptimizer


class TestRuleBasedOptimizer:
    def test_init_default(self):
        opt = RuleBasedOptimizer()
        assert opt.cpu_upper == 80
        assert opt.cpu_lower == 20

    def test_init_custom(self):
        opt = RuleBasedOptimizer(cpu_upper=90, cpu_lower=10)
        assert opt.cpu_upper == 90
        assert opt.cpu_lower == 10

    def test_scale_up_high_cpu(self):
        opt = RuleBasedOptimizer()
        result = opt.decide(cpu_usage=85, memory_usage=50, current_replicas=2)
        assert result["action"] == "scale_up"
        assert result["replicas"] == 3
        assert result["reason"] == "high_cpu"

    def test_scale_up_high_memory(self):
        opt = RuleBasedOptimizer()
        result = opt.decide(cpu_usage=50, memory_usage=90, current_replicas=2)
        assert result["action"] == "scale_up"
        assert result["replicas"] == 3
        assert result["reason"] == "high_memory"

    def test_scale_down_low_load(self):
        opt = RuleBasedOptimizer()
        result = opt.decide(cpu_usage=10, memory_usage=15, current_replicas=3)
        assert result["action"] == "scale_down"
        assert result["replicas"] == 2

    def test_scale_down_min_replicas(self):
        opt = RuleBasedOptimizer()
        result = opt.decide(cpu_usage=10, memory_usage=15, current_replicas=1)
        assert result["action"] == "scale_down"
        assert result["replicas"] == 1  # min 1

    def test_no_action_normal_load(self):
        opt = RuleBasedOptimizer()
        result = opt.decide(cpu_usage=50, memory_usage=50, current_replicas=2)
        assert result["action"] == "no_action"
        assert result["replicas"] == 2

    def test_no_action_cpu_none(self):
        opt = RuleBasedOptimizer()
        result = opt.decide(cpu_usage=None, memory_usage=50, current_replicas=2)
        assert result["action"] == "no_action"
