"""Tests for experiment utilities."""

import pytest
from datetime import datetime, timedelta
from pathlib import Path
import tempfile

from experiments.utils import save_experiment_results, load_experiment_results
from experiments.scenarios import generate_stable_load, generate_spiky_load


class TestExperimentUtils:
    def test_save_and_load_results(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            start = datetime(2025, 2, 17, 20, 0, 0)
            end = start + timedelta(seconds=1.5)
            results = {"test": 123}

            output_dir = save_experiment_results(
                "test_exp", results, start, end,
                base_dir=Path(tmpdir)
            )

            loaded = load_experiment_results(output_dir)
            assert loaded["experiment"] == "test_exp"
            assert loaded["results"] == results
            assert loaded["duration_seconds"] == 1.5


class TestScenarios:
    def test_stable_load_range(self):
        pattern = generate_stable_load(100)
        assert len(pattern) == 100
        assert all(0 <= v <= 100 for v in pattern)

    def test_spiky_load_has_variation(self):
        pattern = generate_spiky_load(200)
        assert max(pattern) - min(pattern) > 30
