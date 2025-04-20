"""Tests for proactive optimizer."""

from optimizer.algorithms.proactive import ProactiveOptimizer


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
        assert result["action"] == "no_action"
        assert result["reason"] == "insufficient_data"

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
