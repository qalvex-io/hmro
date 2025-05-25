"""Tests for HybridOptimizer."""

from optimizer.algorithms import HybridOptimizer
from optimizer.config import DEFAULT_ML_WEIGHT
from tests.helpers import assert_no_action, assert_scale_up


class TestHybridOptimizer:
    def test_init_default_weight(self):
        optimizer = HybridOptimizer()
        assert optimizer.ml_weight == DEFAULT_ML_WEIGHT

    def test_init_custom_weight(self):
        optimizer = HybridOptimizer(ml_weight=0.7)
        assert optimizer.ml_weight == 0.7

    def test_fallback_to_rule_based_when_ml_not_trained(self):
        optimizer = HybridOptimizer()
        # ML is not trained, should use rule-based
        result = optimizer.decide(cpu_usage=85, memory_usage=50, current_replicas=2)
        assert result["action"] == "scale_up"

    def test_uses_rule_based_for_high_cpu(self):
        optimizer = HybridOptimizer()
        result = optimizer.decide(cpu_usage=90, memory_usage=50, current_replicas=2)
        assert_scale_up(result, 3)

    def test_no_action_normal_load(self):
        optimizer = HybridOptimizer()
        result = optimizer.decide(cpu_usage=50, memory_usage=50, current_replicas=2)
        assert_no_action(result)

    def test_adaptive_mode_init(self):
        optimizer = HybridOptimizer(adaptive=True)
        assert optimizer.adaptive is True
        assert optimizer._prediction_errors == []

    def test_tracks_prediction_errors(self):
        optimizer = HybridOptimizer(adaptive=True)
        optimizer._last_prediction = 50.0
        optimizer.decide(cpu_usage=55, memory_usage=40, current_replicas=2)
        assert len(optimizer._prediction_errors) == 1
        assert optimizer._prediction_errors[0] == 5.0

    def test_weight_decreases_on_high_error(self):
        optimizer = HybridOptimizer(ml_weight=0.5, adaptive=True)
        optimizer._prediction_errors = [20.0] * 10  # High errors
        optimizer._adjust_weight()
        assert optimizer.ml_weight == 0.4
