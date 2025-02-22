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
