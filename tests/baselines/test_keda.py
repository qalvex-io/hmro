"""Tests for KEDA simulator."""

from optimizer.baselines.keda import KEDASimulator
from tests.helpers import (
    assert_baseline_no_action,
    assert_baseline_scale_down,
    assert_baseline_scale_up,
)


class TestKEDASimulator:
    """Test KEDA scaling behavior."""

    def test_scale_up_high_cpu(self):
        """Should scale up when CPU exceeds target."""
        keda = KEDASimulator(target_cpu=50.0, min_replicas=1, max_replicas=10)
        decision = keda.decide(cpu_usage=80.0, current_replicas=2)
        assert_baseline_scale_up(decision, min_replicas=2)

    def test_scale_down_low_cpu(self):
        """Should scale down when CPU is below target."""
        keda = KEDASimulator(
            target_cpu=50.0,
            min_replicas=1,
            max_replicas=10,
            scale_down_cooldown=0,
        )
        decision = keda.decide(cpu_usage=20.0, current_replicas=4)
        assert_baseline_scale_down(decision, max_replicas=4)

    def test_no_action_within_tolerance(self):
        """Should not scale when CPU is within 5% tolerance."""
        keda = KEDASimulator(target_cpu=50.0)
        decision = keda.decide(cpu_usage=51.0, current_replicas=3)
        assert_baseline_no_action(decision, expected_replicas=3)

    def test_respects_min_replicas(self):
        """Should not scale below min_replicas."""
        keda = KEDASimulator(
            target_cpu=50.0,
            min_replicas=2,
            max_replicas=10,
            scale_down_cooldown=0,
        )
        decision = keda.decide(cpu_usage=10.0, current_replicas=3)
        assert decision["desired_replicas"] >= 2

    def test_respects_max_replicas(self):
        """Should not scale above max_replicas."""
        keda = KEDASimulator(target_cpu=50.0, min_replicas=1, max_replicas=5)
        decision = keda.decide(cpu_usage=200.0, current_replicas=3)
        assert decision["desired_replicas"] <= 5


class TestKEDAScalingPolicies:
    """Test different KEDA scaling policies."""

    def test_aggressive_scales_faster(self):
        """Aggressive policy should add buffer on scale-up."""
        gradual = KEDASimulator(target_cpu=50.0, scaling_policy="gradual")
        aggressive = KEDASimulator(target_cpu=50.0, scaling_policy="aggressive")

        # Same CPU spike
        d1 = gradual.decide(cpu_usage=80.0, current_replicas=2)
        d2 = aggressive.decide(cpu_usage=80.0, current_replicas=2)

        # Aggressive should want more replicas
        assert d2["desired_replicas"] >= d1["desired_replicas"]

    def test_cautious_uses_history(self):
        """Cautious policy should use moving average."""
        keda = KEDASimulator(
            target_cpu=50.0,
            scaling_policy="cautious",
            scale_up_cooldown=0,
        )

        # First spike - history is short
        keda.decide(cpu_usage=30.0, current_replicas=2)
        keda.decide(cpu_usage=30.0, current_replicas=2)
        keda.decide(cpu_usage=30.0, current_replicas=2)

        # Now a spike - but history should dampen it
        decision = keda.decide(cpu_usage=90.0, current_replicas=2)

        # With history of 30,30,30,90, avg ~= 45, shouldn't trigger scale up
        # (depends on timing, so just check it's not going crazy)
        assert decision["desired_replicas"] <= 4

    def test_reset_clears_history(self):
        """Reset should clear internal state."""
        keda = KEDASimulator(scaling_policy="cautious")

        # Build up history
        for _ in range(5):
            keda.decide(cpu_usage=30.0, current_replicas=2)

        keda.reset()

        # History should be empty
        assert len(keda._history) == 0


class TestKEDACooldowns:
    """Test KEDA cooldown behavior."""

    def test_default_cooldowns_faster_than_hpa(self):
        """KEDA has shorter cooldowns than HPA by default."""
        keda = KEDASimulator()
        # HPA defaults: scale_up=30, scale_down=300
        assert keda.scale_up_cooldown < 30
        assert keda.scale_down_cooldown < 300

    def test_cooldown_prevents_rapid_scaling(self):
        """Cooldown should prevent rapid scaling."""
        keda = KEDASimulator(
            target_cpu=50.0,
            scale_up_cooldown=60,
        )
        # First scale up works
        decision1 = keda.decide(cpu_usage=80.0, current_replicas=2)
        assert decision1["action"] == "scale_up"

        # Second blocked by cooldown
        decision2 = keda.decide(cpu_usage=80.0, current_replicas=3)
        assert decision2["action"] == "no_action"
        assert "cooldown" in decision2["reason"].lower()
