"""YAML configuration loader."""

from pathlib import Path

import yaml

from .config import DEFAULT_LOOP_INTERVAL, DEFAULT_NAMESPACE
from .runner import DeploymentConfig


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
