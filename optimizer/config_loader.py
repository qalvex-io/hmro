"""YAML configuration loader for optimizer settings."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import (
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_CPU_LOWER,
    DEFAULT_CPU_UPPER,
    DEFAULT_LOOP_INTERVAL,
    DEFAULT_MEMORY_LOWER,
    DEFAULT_MEMORY_UPPER,
    DEFAULT_NAMESPACE,
    DEFAULT_PROMETHEUS_URL,
    DEFAULT_TIMEOUT,
    MAX_REPLICAS,
    MIN_REPLICAS,
)


class ConfigError(Exception):
    """Configuration validation error."""

    pass


@dataclass
class PrometheusConfig:
    """Prometheus connection settings."""

    url: str = DEFAULT_PROMETHEUS_URL
    timeout: int = DEFAULT_TIMEOUT


@dataclass
class DeploymentSettings:
    """Settings for a single deployment."""

    name: str
    namespace: str = DEFAULT_NAMESPACE
    interval: int = DEFAULT_LOOP_INTERVAL
    cooldown: int = DEFAULT_COOLDOWN_SECONDS
    cpu_upper: int = DEFAULT_CPU_UPPER
    cpu_lower: int = DEFAULT_CPU_LOWER
    memory_upper: int = DEFAULT_MEMORY_UPPER
    memory_lower: int = DEFAULT_MEMORY_LOWER
    min_replicas: int = MIN_REPLICAS
    max_replicas: int = MAX_REPLICAS


@dataclass
class OptimizerConfig:
    """Complete optimizer configuration."""

    prometheus: PrometheusConfig = field(default_factory=PrometheusConfig)
    deployments: list[DeploymentSettings] = field(default_factory=list)
    parallel: bool = False
    simulation: bool = False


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
        config = yaml.safe_load(f)
    return config if config else {}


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

        # Validate interval
        if "interval" in deploy:
            interval = deploy["interval"]
            if not isinstance(interval, int) or interval < 1:
                errors.append(f"Deployment {i}: 'interval' must be a positive integer")

        # Validate thresholds
        for key in ["cpu_upper", "cpu_lower", "memory_upper", "memory_lower"]:
            if key in deploy:
                val = deploy[key]
                if not isinstance(val, int) or not 0 <= val <= 100:
                    errors.append(f"Deployment {i}: '{key}' must be 0-100")

        # Validate replicas
        min_rep = deploy.get("min_replicas")
        max_rep = deploy.get("max_replicas")
        if min_rep is not None and max_rep is not None:
            if min_rep > max_rep:
                errors.append(f"Deployment {i}: 'min_replicas' cannot exceed 'max_replicas'")

    return errors


def parse_config(config: dict) -> OptimizerConfig:
    """Parse raw config dict into OptimizerConfig object.

    Args:
        config: Validated configuration dictionary

    Returns:
        OptimizerConfig with all settings
    """
    defaults = config.get("defaults", {})

    # Prometheus settings
    prom_config = config.get("prometheus", {})
    prometheus = PrometheusConfig(
        url=prom_config.get("url", DEFAULT_PROMETHEUS_URL),
        timeout=prom_config.get("timeout", DEFAULT_TIMEOUT),
    )

    # Parse deployments with defaults
    deployments = []
    for deploy in config.get("deployments", []):
        deployments.append(
            DeploymentSettings(
                name=deploy["name"],
                namespace=deploy.get("namespace", defaults.get("namespace", DEFAULT_NAMESPACE)),
                interval=deploy.get("interval", defaults.get("interval", DEFAULT_LOOP_INTERVAL)),
                cooldown=deploy.get("cooldown", defaults.get("cooldown", DEFAULT_COOLDOWN_SECONDS)),
                cpu_upper=deploy.get("cpu_upper", defaults.get("cpu_upper", DEFAULT_CPU_UPPER)),
                cpu_lower=deploy.get("cpu_lower", defaults.get("cpu_lower", DEFAULT_CPU_LOWER)),
                memory_upper=deploy.get(
                    "memory_upper", defaults.get("memory_upper", DEFAULT_MEMORY_UPPER)
                ),
                memory_lower=deploy.get(
                    "memory_lower", defaults.get("memory_lower", DEFAULT_MEMORY_LOWER)
                ),
                min_replicas=deploy.get("min_replicas", defaults.get("min_replicas", MIN_REPLICAS)),
                max_replicas=deploy.get("max_replicas", defaults.get("max_replicas", MAX_REPLICAS)),
            )
        )

    return OptimizerConfig(
        prometheus=prometheus,
        deployments=deployments,
        parallel=config.get("parallel", False),
        simulation=config.get("simulation", False),
    )


def load_and_parse(path: str | Path) -> OptimizerConfig:
    """Load, validate, and parse configuration file.

    Args:
        path: Path to YAML configuration file

    Returns:
        Parsed OptimizerConfig

    Raises:
        ConfigError: If validation fails
        FileNotFoundError: If file doesn't exist
    """
    config = load_config(path)
    errors = validate_config(config)
    if errors:
        raise ConfigError("\n".join(errors))
    return parse_config(config)
