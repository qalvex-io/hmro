"""Tests for threshold scaler."""

from optimizer.baselines.threshold import ThresholdScaler


class TestThresholdScaler:
    """Test simple threshold scaling behavior."""

    def test_scale_up_above_threshold(self):
        """Should scale up when CPU exceeds upper threshold."""
        scaler = ThresholdScaler(upper_threshold=70.0)
        decision = scaler.decide(cpu_usage=80.0, current_replicas=2)

        assert decision["action"] == "scale_up"
        assert decision["desired_replicas"] == 3

    def test_scale_down_below_threshold(self):
        """Should scale down when CPU is below lower threshold."""
        scaler = ThresholdScaler(lower_threshold=30.0)
        decision = scaler.decide(cpu_usage=20.0, current_replicas=4)

        assert decision["action"] == "scale_down"
        assert decision["desired_replicas"] == 3

    def test_no_action_within_thresholds(self):
        """Should not scale when CPU is between thresholds."""
        scaler = ThresholdScaler(upper_threshold=70.0, lower_threshold=30.0)
        decision = scaler.decide(cpu_usage=50.0, current_replicas=3)

        assert decision["action"] == "no_action"
        assert decision["desired_replicas"] == 3

    def test_respects_max_replicas(self):
        """Should not scale above max_replicas."""
        scaler = ThresholdScaler(max_replicas=5)
        decision = scaler.decide(cpu_usage=90.0, current_replicas=5)

        assert decision["action"] == "no_action"
        assert decision["desired_replicas"] == 5

    def test_respects_min_replicas(self):
        """Should not scale below min_replicas."""
        scaler = ThresholdScaler(min_replicas=2)
        decision = scaler.decide(cpu_usage=10.0, current_replicas=2)

        assert decision["action"] == "no_action"
        assert decision["desired_replicas"] == 2

    def test_no_cooldown(self):
        """Should scale every call without cooldown."""
        scaler = ThresholdScaler(upper_threshold=70.0)

        # First scale up
        d1 = scaler.decide(cpu_usage=80.0, current_replicas=2)
        assert d1["action"] == "scale_up"

        # Immediate second scale up (no cooldown)
        d2 = scaler.decide(cpu_usage=80.0, current_replicas=3)
        assert d2["action"] == "scale_up"
        assert d2["desired_replicas"] == 4
