"""Tests for experiment utilities."""

import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from experiments.scenarios import (
    generate_daily_pattern,
    generate_spiky_load,
    generate_stable_load,
)
from experiments.utils import (
    aggregate_results,
    load_experiment_results,
    save_experiment_results,
)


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

    def test_aggregate_results(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            # Save two experiments
            start1 = datetime(2025, 2, 17, 20, 0, 0)
            start2 = datetime(2025, 2, 17, 21, 0, 0)
            save_experiment_results("exp1", {"a": 1}, start1, start1, base_dir=base)
            save_experiment_results("exp2", {"b": 2}, start2, start2, base_dir=base)

            results = aggregate_results(base_dir=base)
            assert len(results) == 2
            assert results[0]["experiment"] == "exp1"
            assert results[1]["experiment"] == "exp2"


class TestScenarios:
    def test_stable_load_range(self):
        pattern = generate_stable_load(100)
        assert len(pattern) == 100
        assert all(0 <= v <= 100 for v in pattern)

    def test_spiky_load_has_variation(self):
        pattern = generate_spiky_load(200)
        assert max(pattern) - min(pattern) > 30

    def test_daily_pattern_cycles(self):
        pattern = generate_daily_pattern(100)
        assert len(pattern) == 100
        assert all(0 <= v <= 100 for v in pattern)
        # Should have peaks and valleys
        assert max(pattern) > 60
        assert min(pattern) < 40
