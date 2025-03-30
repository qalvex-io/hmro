#!/usr/bin/env python3
"""HMRO - Hybrid Microservice Resource Optimizer."""

import argparse
import logging
import sys
import time

from optimizer.config_loader import ConfigError, load_and_parse
from optimizer.loop import OptimizationLoop

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False) -> None:
    """Configure logging with appropriate level and format."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def run_single(args):
    """Run optimizer for a single deployment."""
    loop = OptimizationLoop(
        deployment_name=args.deployment,
        namespace=args.namespace,
        interval=args.interval,
        simulation=args.simulation,
    )
    loop.run()


def run_from_config(config_path: str, cli_simulation: bool = False):
    """Run optimizer using configuration file."""
    try:
        config = load_and_parse(config_path)
    except FileNotFoundError:
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)
    except ConfigError as e:
        logger.error(f"Config validation failed:\n{e}")
        sys.exit(1)

    logger.info(f"Loaded {len(config.deployments)} deployment(s) from config")
    logger.info(f"Prometheus: {config.prometheus.url}")

    simulation = cli_simulation or config.simulation

    # Create loops for each deployment
    loops: list[OptimizationLoop] = []
    for deploy in config.deployments:
        loop = OptimizationLoop(
            deployment_name=deploy.name,
            namespace=deploy.namespace,
            interval=deploy.interval,
            cooldown=deploy.cooldown,
            simulation=simulation,
            prometheus_url=config.prometheus.url,
            cpu_upper=deploy.cpu_upper,
            cpu_lower=deploy.cpu_lower,
            memory_upper=deploy.memory_upper,
            memory_lower=deploy.memory_lower,
            min_replicas=deploy.min_replicas,
            max_replicas=deploy.max_replicas,
        )
        loops.append(loop)
        logger.info(f"  {deploy.name}: thresholds={deploy.cpu_lower}-{deploy.cpu_upper}% CPU")

    logger.info("Starting optimization loops...")
    try:
        while True:
            for loop in loops:
                try:
                    loop.run_once()
                except Exception as e:
                    logger.error(f"Error optimizing {loop.deployment_name}: {e}")

            min_interval = min(d.interval for d in config.deployments)
            time.sleep(min_interval)
    except KeyboardInterrupt:
        logger.info("Stopping...")
        for loop in loops:
            loop.stop()


def main():
    parser = argparse.ArgumentParser(description="HMRO - Resource Optimizer")
    parser.add_argument("deployment", nargs="?", help="Deployment name to optimize")
    parser.add_argument("--config", "-c", help="Path to YAML configuration file")
    parser.add_argument("--namespace", default="default", help="Kubernetes namespace")
    parser.add_argument("--interval", type=int, default=30, help="Loop interval in seconds")
    parser.add_argument("--simulation", action="store_true", help="Run without actual scaling")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)

    if args.config:
        run_from_config(args.config, args.simulation)
    elif args.deployment:
        run_single(args)
    else:
        parser.error("Either deployment name or --config is required")


if __name__ == "__main__":
    main()
