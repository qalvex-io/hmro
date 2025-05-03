"""Tests for HPA simulator."""

from optimizer.baselines.hpa import HPASimulator
from tests.helpers import (
    assert_baseline_no_action,
    assert_baseline_scale_down,
    assert_baseline_scale_up,
)


class TestHPASimulator:
    """Test HPA scaling behavior."""

    def test_scale_up_high_cpu(self):
        """Should scale up when CPU exceeds target."""
        hpa = HPASimulator(target_cpu=50.0, min_replicas=1, max_replicas=10)
        decision = hpa.decide(cpu_usage=80.0, current_replicas=2)
        assert_baseline_scale_up(decision, min_replicas=2)

    def test_scale_down_low_cpu(self):
        """Should scale down when CPU is below target."""
        hpa = HPASimulator(
            target_cpu=50.0,
            min_replicas=1,
            max_replicas=10,
            scale_down_cooldown=0,  # Disable cooldown for test
        )
        decision = hpa.decide(cpu_usage=20.0, current_replicas=4)
        assert_baseline_scale_down(decision, max_replicas=4)

    def test_no_action_within_tolerance(self):
        """Should not scale when CPU is within tolerance."""
        hpa = HPASimulator(target_cpu=50.0, tolerance=0.1)
        decision = hpa.decide(cpu_usage=52.0, current_replicas=3)
        assert_baseline_no_action(decision, expected_replicas=3)

    def test_respects_min_replicas(self):
        """Should not scale below min_replicas."""
        hpa = HPASimulator(
            target_cpu=50.0,
            min_replicas=2,
            max_replicas=10,
            scale_down_cooldown=0,
        )
        decision = hpa.decide(cpu_usage=10.0, current_replicas=3)

        assert decision["desired_replicas"] >= 2

    def test_respects_max_replicas(self):
        """Should not scale above max_replicas."""
        hpa = HPASimulator(target_cpu=50.0, min_replicas=1, max_replicas=5)
        decision = hpa.decide(cpu_usage=200.0, current_replicas=3)

        assert decision["desired_replicas"] <= 5

    def test_cooldown_prevents_rapid_scaling(self):
        """Cooldown should prevent rapid scaling."""
        hpa = HPASimulator(
            target_cpu=50.0,
            scale_up_cooldown=60,
        )
        # First scale up should work
        decision1 = hpa.decide(cpu_usage=80.0, current_replicas=2)
        assert decision1["action"] == "scale_up"

        # Second scale up should be blocked by cooldown
        decision2 = hpa.decide(cpu_usage=80.0, current_replicas=3)
        assert decision2["action"] == "no_action"
        assert "cooldown" in decision2["reason"].lower()
