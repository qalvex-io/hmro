"""Load pattern generators for experiments."""

import math
import random

from .utils import clamp


def generate_stable_load(length: int = 100, base: float = 50.0) -> list[float]:
    """Generate stable load around base value."""
    pattern = []
    for _ in range(length):
        noise = random.gauss(0, 5)
        value = clamp(base + noise)
        pattern.append(value)
    return pattern


def generate_spiky_load(length: int = 100, spike_prob: float = 0.15) -> list[float]:
    """Generate load pattern with random spikes."""
    pattern = []
    base = 50.0
    for _ in range(length):
        if random.random() < spike_prob:
            spike = random.choice([-35, -25, 30, 40])
        else:
            spike = 0
        noise = random.gauss(0, 8)
        value = clamp(base + spike + noise)
        pattern.append(value)
    return pattern


def generate_daily_pattern(length: int = 100) -> list[float]:
    """Generate load pattern simulating daily traffic."""
    pattern = []
    for i in range(length):
        # Simulate 24h cycle
        hour = (i * 24 / length) % 24
        # Peak at 10-14, low at 2-6
        base = 30 + 40 * math.sin((hour - 6) * math.pi / 12)
        base = clamp(base, 10, 90)
        noise = random.gauss(0, 5)
        value = clamp(base + noise)
        pattern.append(value)
    return pattern


def generate_burst_load(
    length: int = 100,
    burst_start: float = 0.4,
    burst_duration: float = 0.2,
    burst_level: float = 90.0,
    base_level: float = 40.0,
) -> list[float]:
    """Generate load with sudden burst.

    Args:
        length: Total pattern length
        burst_start: When burst starts (0-1 fraction of length)
        burst_duration: How long burst lasts (0-1 fraction)
        burst_level: CPU level during burst
        base_level: Normal CPU level
    """
    pattern = []
    burst_start_idx = int(length * burst_start)
    burst_end_idx = int(length * (burst_start + burst_duration))

    for i in range(length):
        if burst_start_idx <= i < burst_end_idx:
            base = burst_level
        else:
            base = base_level
        noise = random.gauss(0, 3)
        value = clamp(base + noise)
        pattern.append(value)
    return pattern


def generate_ramp_load(
    length: int = 100,
    start_level: float = 20.0,
    end_level: float = 80.0,
    ramp_up: bool = True,
) -> list[float]:
    """Generate gradually increasing or decreasing load.

    Args:
        length: Total pattern length
        start_level: Starting CPU level
        end_level: Ending CPU level
        ramp_up: If True, ramp up; if False, ramp down
    """
    pattern = []
    if not ramp_up:
        start_level, end_level = end_level, start_level

    for i in range(length):
        progress = i / (length - 1) if length > 1 else 0
        base = start_level + (end_level - start_level) * progress
        noise = random.gauss(0, 3)
        value = clamp(base + noise)
        pattern.append(value)
    return pattern
