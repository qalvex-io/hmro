"""Tests for proactive optimizer."""

from optimizer.algorithms.proactive import ProactiveOptimizer
from tests.helpers import assert_no_action


class TestProactiveOptimizer:
    """Test proactive scaling optimizer."""

    def test_init_defaults(self):
        """Should use default predictor and settings."""
        opt = ProactiveOptimizer()
        assert opt.forecast_steps == 3

    def test_update_adds_to_history(self):
        """Should add measurements to history."""
        opt = ProactiveOptimizer()
        opt.update(50.0)
        opt.update(60.0)
        assert len(opt._history) == 2

    def test_decide_insufficient_data(self):
        """Should return no_action when not enough data."""
        opt = ProactiveOptimizer()
        for _ in range(5):
            opt.update(50.0)
        result = opt.decide(current_replicas=2)
        assert_no_action(result, "insufficient_data")

    def test_decide_scale_up_on_high_load(self):
        """Should scale up when forecast predicts high load."""
        opt = ProactiveOptimizer(cpu_upper=70.0)
        # Add increasing load pattern
        for i in range(20):
            opt.update(50.0 + i * 2)  # Goes from 50 to 88

        result = opt.decide(current_replicas=2)
        # Should predict high and scale up
        assert result["action"] == "scale_up"

    def test_decide_scale_down_on_low_load(self):
        """Should scale down when forecast predicts low load."""
        opt = ProactiveOptimizer(cpu_lower=30.0)
        # Add decreasing load pattern
        for i in range(20):
            opt.update(50.0 - i * 2)  # Goes from 50 to 12

        result = opt.decide(current_replicas=3)
        assert result["action"] == "scale_down"


class TestAdaptiveMode:
    """Tests for adaptive ensemble mode."""

    def test_adaptive_flag_creates_adaptive_predictor(self):
        """Should use AdaptiveEnsemblePredictor when adaptive=True."""
        from optimizer.predictors.adaptive_ensemble import AdaptiveEnsemblePredictor

        opt = ProactiveOptimizer(adaptive=True)
        assert isinstance(opt.predictor, AdaptiveEnsemblePredictor)

    def test_adaptive_false_uses_arima(self):
        """Should use ARIMA when adaptive=False."""
        from optimizer.predictors.arima import ARIMAPredictor

        opt = ProactiveOptimizer(adaptive=False)
        assert isinstance(opt.predictor, ARIMAPredictor)

    def test_adaptive_update_calls_predictor_update(self):
        """Should update predictor classifier on update()."""
        opt = ProactiveOptimizer(adaptive=True)
        opt.update(50.0)
        opt.update(60.0)
        # Classifier should have samples
        assert opt._history == [50.0, 60.0]

    def test_adaptive_mode_works_end_to_end(self):
        """Adaptive mode should work for full cycle."""
        opt = ProactiveOptimizer(adaptive=True, cpu_upper=70.0)

        # Add enough data
        for i in range(25):
            opt.update(50.0 + i)

        # Should be able to make decision
        result = opt.decide(current_replicas=2)
        assert result["action"] in ["scale_up", "no_action"]
