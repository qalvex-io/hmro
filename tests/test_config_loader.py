"""Tests for configuration loader."""

import tempfile

import pytest

from optimizer.config_loader import get_deployments, load_config, validate_config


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


class TestGetDeployments:
    def test_basic_deployment(self):
        config = {"deployments": [{"name": "my-app"}]}
        deployments = get_deployments(config)

        assert len(deployments) == 1
        assert deployments[0].name == "my-app"

    def test_uses_defaults(self):
        config = {
            "defaults": {"namespace": "prod", "interval": 60},
            "deployments": [{"name": "my-app"}],
        }
        deployments = get_deployments(config)

        assert deployments[0].namespace == "prod"
        assert deployments[0].interval == 60

    def test_override_defaults(self):
        config = {
            "defaults": {"namespace": "prod", "interval": 60},
            "deployments": [{"name": "my-app", "namespace": "staging", "interval": 15}],
        }
        deployments = get_deployments(config)

        assert deployments[0].namespace == "staging"
        assert deployments[0].interval == 15

    def test_multiple_deployments(self):
        config = {
            "deployments": [
                {"name": "api"},
                {"name": "worker"},
            ]
        }
        deployments = get_deployments(config)

        assert len(deployments) == 2
        assert deployments[0].name == "api"
        assert deployments[1].name == "worker"
