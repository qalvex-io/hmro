"""Test helper functions and assertions."""

from typing import Any


def assert_scale_up(result: dict[str, Any], expected_replicas: int, reason: str | None = None):
    """Check that result is a scale_up action."""
    assert result["action"] == "scale_up", f"Expected scale_up, got {result['action']}"
    assert result["replicas"] == expected_replicas
    if reason:
        assert result["reason"] == reason


def assert_scale_down(result: dict[str, Any], expected_replicas: int, reason: str | None = None):
    """Check that result is a scale_down action."""
    assert result["action"] == "scale_down", f"Expected scale_down, got {result['action']}"
    assert result["replicas"] == expected_replicas
    if reason:
        assert result["reason"] == reason


def assert_no_action(result: dict[str, Any], reason: str | None = None):
    """Check that result is no_action."""
    assert result["action"] == "no_action", f"Expected no_action, got {result['action']}"
    if reason:
        assert result["reason"] == reason


def assert_in_range(value: float, min_val: float, max_val: float, name: str = "value"):
    """Check that value is within range."""
    assert min_val <= value <= max_val, f"{name} {value} not in [{min_val}, {max_val}]"


def assert_valid_prediction(prediction: float, min_val: float = 0.0, max_val: float = 100.0):
    """Check that prediction is a valid percentage."""
    assert_in_range(prediction, min_val, max_val, "prediction")


# Baseline helpers (use desired_replicas instead of replicas)


def assert_baseline_scale_up(result: dict[str, Any], min_replicas: int | None = None):
    """Check baseline scaler scale_up action."""
    assert result["action"] == "scale_up", f"Expected scale_up, got {result['action']}"
    if min_replicas is not None:
        assert result["desired_replicas"] > min_replicas


def assert_baseline_scale_down(result: dict[str, Any], max_replicas: int | None = None):
    """Check baseline scaler scale_down action."""
    assert result["action"] == "scale_down", f"Expected scale_down, got {result['action']}"
    if max_replicas is not None:
        assert result["desired_replicas"] < max_replicas


def assert_baseline_no_action(result: dict[str, Any], expected_replicas: int | None = None):
    """Check baseline scaler no_action."""
    assert result["action"] == "no_action", f"Expected no_action, got {result['action']}"
    if expected_replicas is not None:
        assert result["desired_replicas"] == expected_replicas
