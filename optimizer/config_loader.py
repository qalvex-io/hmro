"""YAML configuration loader."""

from pathlib import Path

import yaml

from .config import DEFAULT_LOOP_INTERVAL, DEFAULT_NAMESPACE
from .runner import DeploymentConfig


class ConfigError(Exception):
    """Configuration validation error."""

    pass


def validate_config(config: dict) -> list[str]:
    """Validate configuration dictionary.

    Args:
        config: Configuration dictionary to validate

    Returns:
        List of validation error messages (empty if valid)
    """
    errors = []

    if not config:
        errors.append("Configuration is empty")
        return errors

    deployments = config.get("deployments")
    if not deployments:
        errors.append("No deployments configured")
        return errors

    if not isinstance(deployments, list):
        errors.append("'deployments' must be a list")
        return errors

    for i, deploy in enumerate(deployments):
        if not isinstance(deploy, dict):
            errors.append(f"Deployment {i}: must be a dictionary")
            continue

        if "name" not in deploy:
            errors.append(f"Deployment {i}: missing required 'name' field")

        if "interval" in deploy:
            interval = deploy["interval"]
            if not isinstance(interval, int) or interval < 1:
                errors.append(f"Deployment {i}: 'interval' must be a positive integer")

    return errors


def load_config(path: str | Path) -> dict:
    """Load configuration from YAML file.

    Args:
        path: Path to YAML configuration file

    Returns:
        Parsed configuration dictionary

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML parsing fails
    """
    path = Path(path)
    with open(path) as f:
        return yaml.safe_load(f)


def get_deployments(config: dict) -> list[DeploymentConfig]:
    """Extract deployment configurations from config dict.

    Args:
        config: Parsed configuration dictionary

    Returns:
        List of DeploymentConfig objects
    """
    deployments = []
    defaults = config.get("defaults", {})

    for deploy in config.get("deployments", []):
        name = deploy["name"]
        namespace = deploy.get("namespace", defaults.get("namespace", DEFAULT_NAMESPACE))
        interval = deploy.get("interval", defaults.get("interval", DEFAULT_LOOP_INTERVAL))

        deployments.append(
            DeploymentConfig(
                name=name,
                namespace=namespace,
                interval=interval,
            )
        )

    return deployments
