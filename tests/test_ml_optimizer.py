"""Tests for MLOptimizer."""

import pytest
import numpy as np
from optimizer.algorithms import MLOptimizer
from optimizer.predictors import RandomForestPredictor
from optimizer.config import (
    DEFAULT_CPU_UPPER, DEFAULT_CPU_LOWER,
    DEFAULT_WINDOW_SIZE, MIN_TRAINING_SAMPLES
)


class TestMLOptimizer:
    def test_init_default_predictor(self):
        optimizer = MLOptimizer()
        assert optimizer.predictor is not None

    def test_update_adds_to_history(self):
        optimizer = MLOptimizer()
        optimizer.update(50.0)
        optimizer.update(60.0)
        assert len(optimizer._history) == 2

    def test_train_requires_enough_data(self):
        optimizer = MLOptimizer(window_size=5)
        for i in range(10):
            optimizer.update(50.0 + i)
        # 10 samples, window=5, need 10+5=15 for training
        assert optimizer.train() is False

    def test_train_with_enough_data(self):
        optimizer = MLOptimizer(window_size=5)
        for i in range(20):
            optimizer.update(50.0 + i * 2)
        assert optimizer.train() is True
        assert optimizer._is_trained is True

    def test_decide_before_training(self):
        optimizer = MLOptimizer()
        result = optimizer.decide(current_replicas=2)
        assert result["action"] == "no_action"

    def test_decide_after_training(self):
        optimizer = MLOptimizer(window_size=5, cpu_upper=80.0)
        # Add increasing CPU data
        for i in range(25):
            optimizer.update(40.0 + i * 2)  # 40, 42, 44, ... 88
        optimizer.train()

        result = optimizer.decide(current_replicas=2)
        # Prediction should be high, should scale up
        assert result["action"] in ["scale_up", "no_action"]
        assert "predicted_cpu" in result

    def test_defaults_from_config(self):
        optimizer = MLOptimizer()
        assert optimizer.cpu_upper == DEFAULT_CPU_UPPER
        assert optimizer.cpu_lower == DEFAULT_CPU_LOWER
        assert optimizer.window_size == DEFAULT_WINDOW_SIZE

    def test_min_training_samples(self):
        optimizer = MLOptimizer()
        min_required = DEFAULT_WINDOW_SIZE + MIN_TRAINING_SAMPLES
        for i in range(min_required - 1):
            optimizer.update(50.0)
        assert optimizer.train() is False

        optimizer.update(50.0)
        assert optimizer.train() is True
