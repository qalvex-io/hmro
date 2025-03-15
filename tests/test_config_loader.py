"""Tests for configuration loader."""

import tempfile

import pytest

from optimizer.config_loader import (
    ConfigError,
    OptimizerConfig,
    load_and_parse,
    load_config,
    parse_config,
    validate_config,
)


class TestLoadConfig:
    def test_load_valid_yaml(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("deployments:\n  - name: test\n")
            f.flush()

            config = load_config(f.name)
            assert config["deployments"][0]["name"] == "test"

    def test_load_nonexistent_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")

    def test_load_empty_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("")
            f.flush()

            config = load_config(f.name)
            assert config == {}


class TestValidateConfig:
    def test_empty_config(self):
        errors = validate_config({})
        assert "Configuration is empty" in errors

    def test_none_config(self):
        errors = validate_config(None)
        assert "Configuration is empty" in errors

    def test_valid_config(self):
        config = {"deployments": [{"name": "test-deploy"}]}
        errors = validate_config(config)
        assert errors == []

    def test_missing_name(self):
        config = {"deployments": [{"namespace": "test"}]}
        errors = validate_config(config)
        assert any("missing required 'name'" in e for e in errors)

    def test_invalid_interval(self):
        config = {"deployments": [{"name": "test", "interval": -1}]}
        errors = validate_config(config)
        assert any("positive integer" in e for e in errors)

    def test_invalid_threshold(self):
        config = {"deployments": [{"name": "test", "cpu_upper": 150}]}
        errors = validate_config(config)
        assert any("must be 0-100" in e for e in errors)

    def test_invalid_replica_range(self):
        config = {"deployments": [{"name": "test", "min_replicas": 10, "max_replicas": 5}]}
        errors = validate_config(config)
        assert any("cannot exceed" in e for e in errors)

    def test_deployments_not_a_list(self):
        config = {"deployments": {"name": "test"}}
        errors = validate_config(config)
        assert any("must be a list" in e for e in errors)

    def test_deployment_not_a_dict(self):
        config = {"deployments": ["just-a-string"]}
        errors = validate_config(config)
        assert any("must be a dictionary" in e for e in errors)

    def test_zero_interval(self):
        config = {"deployments": [{"name": "test", "interval": 0}]}
        errors = validate_config(config)
        assert any("positive integer" in e for e in errors)

    def test_string_interval(self):
        config = {"deployments": [{"name": "test", "interval": "30"}]}
        errors = validate_config(config)
        assert any("positive integer" in e for e in errors)

    def test_boundary_thresholds_valid(self):
        config = {"deployments": [{"name": "test", "cpu_upper": 100, "cpu_lower": 0}]}
        errors = validate_config(config)
        assert errors == []

    def test_negative_threshold(self):
        config = {"deployments": [{"name": "test", "cpu_lower": -10}]}
        errors = validate_config(config)
        assert any("must be 0-100" in e for e in errors)


class TestParseConfig:
    def test_basic_deployment(self):
        config = {"deployments": [{"name": "my-app"}]}
        result = parse_config(config)

        assert isinstance(result, OptimizerConfig)
        assert len(result.deployments) == 1
        assert result.deployments[0].name == "my-app"

    def test_uses_defaults(self):
        config = {
            "defaults": {"namespace": "prod", "interval": 60},
            "deployments": [{"name": "my-app"}],
        }
        result = parse_config(config)

        assert result.deployments[0].namespace == "prod"
        assert result.deployments[0].interval == 60

    def test_override_defaults(self):
        config = {
            "defaults": {"namespace": "prod", "interval": 60},
            "deployments": [{"name": "my-app", "namespace": "staging", "interval": 15}],
        }
        result = parse_config(config)

        assert result.deployments[0].namespace == "staging"
        assert result.deployments[0].interval == 15

    def test_thresholds_parsing(self):
        config = {"deployments": [{"name": "api", "cpu_upper": 70, "cpu_lower": 30}]}
        result = parse_config(config)

        assert result.deployments[0].cpu_upper == 70
        assert result.deployments[0].cpu_lower == 30

    def test_prometheus_settings(self):
        config = {
            "prometheus": {"url": "http://prom:9090", "timeout": 30},
            "deployments": [{"name": "test"}],
        }
        result = parse_config(config)

        assert result.prometheus.url == "http://prom:9090"
        assert result.prometheus.timeout == 30

    def test_global_settings(self):
        config = {
            "parallel": True,
            "simulation": True,
            "deployments": [{"name": "test"}],
        }
        result = parse_config(config)

        assert result.parallel is True
        assert result.simulation is True

    def test_multiple_deployments(self):
        config = {
            "deployments": [
                {"name": "api", "cpu_upper": 70},
                {"name": "worker", "cpu_upper": 90},
            ]
        }
        result = parse_config(config)

        assert len(result.deployments) == 2
        assert result.deployments[0].cpu_upper == 70
        assert result.deployments[1].cpu_upper == 90


class TestLoadAndParse:
    def test_valid_config(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("deployments:\n  - name: test\n")
            f.flush()

            result = load_and_parse(f.name)
            assert isinstance(result, OptimizerConfig)
            assert result.deployments[0].name == "test"

    def test_invalid_config_raises(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("deployments:\n  - namespace: test\n")
            f.flush()

            with pytest.raises(ConfigError):
                load_and_parse(f.name)

    def test_nonexistent_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_and_parse("/nonexistent/config.yaml")
