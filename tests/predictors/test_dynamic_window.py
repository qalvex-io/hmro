"""Tests for DynamicWindowSelector."""

from optimizer.predictors import DynamicWindowSelector, WorkloadType
from optimizer.predictors.classifier import WINDOW_SIZE_CONFIG


class TestDynamicWindowSelector:
    """Tests for DynamicWindowSelector."""

    def test_initial_window_size(self):
        """Test initial window size is default."""
        selector = DynamicWindowSelector()
        assert selector.get_window_size() == 5

    def test_stable_workload_window(self):
        """Test stable workload gets larger window."""
        selector = DynamicWindowSelector(classifier_window=10)

        # Add stable values
        for _ in range(15):
            selector.add_sample(50.0)

        window = selector.get_window_size()
        assert window == WINDOW_SIZE_CONFIG[WorkloadType.STABLE]["default"]

    def test_spiky_workload_window(self):
        """Test spiky workload gets smaller window."""
        selector = DynamicWindowSelector(classifier_window=10)

        # Add spiky values (alternating high/low)
        for i in range(20):
            selector.add_sample(20.0 if i % 2 == 0 else 80.0)

        window = selector.get_window_size()
        assert window == WINDOW_SIZE_CONFIG[WorkloadType.SPIKY]["default"]

    def test_trending_workload_window(self):
        """Test trending workload gets medium window."""
        selector = DynamicWindowSelector(classifier_window=10)

        # Add trending values (steady increase)
        for i in range(20):
            selector.add_sample(30.0 + i * 2)

        window = selector.get_window_size()
        assert window == WINDOW_SIZE_CONFIG[WorkloadType.TRENDING]["default"]


class TestWindowSizeConfig:
    """Tests for window size configuration."""

    def test_stable_config_exists(self):
        """Test stable config exists."""
        assert WorkloadType.STABLE in WINDOW_SIZE_CONFIG
        config = WINDOW_SIZE_CONFIG[WorkloadType.STABLE]
        assert "min" in config
        assert "default" in config
        assert "max" in config

    def test_spiky_config_exists(self):
        """Test spiky config exists."""
        assert WorkloadType.SPIKY in WINDOW_SIZE_CONFIG

    def test_spiky_has_smaller_window(self):
        """Test spiky has smaller default than stable."""
        spiky = WINDOW_SIZE_CONFIG[WorkloadType.SPIKY]["default"]
        stable = WINDOW_SIZE_CONFIG[WorkloadType.STABLE]["default"]
        assert spiky < stable
