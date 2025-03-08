#!/usr/bin/env python3
"""HMRO - Hybrid Microservice Resource Optimizer."""

import argparse
import logging
import sys
import time

from optimizer.config_loader import get_deployments, load_config, validate_config
from optimizer.loop import OptimizationLoop
from optimizer.runner import MultiDeploymentRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def run_single(args):
    """Run optimizer for a single deployment."""
    loop = OptimizationLoop(
        deployment_name=args.deployment,
        namespace=args.namespace,
        interval=args.interval,
        simulation=args.simulation,
    )
    loop.run()


def run_from_config(config_path: str, simulation: bool = False):
    """Run optimizer using configuration file."""
    try:
        config = load_config(config_path)
    except FileNotFoundError:
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)

    errors = validate_config(config)
    if errors:
        for error in errors:
            logger.error(f"Config error: {error}")
        sys.exit(1)

    deployments = get_deployments(config)
    if not deployments:
        logger.error("No deployments configured")
        sys.exit(1)

    logger.info(f"Loaded {len(deployments)} deployment(s) from config")

    runner = MultiDeploymentRunner(parallel=config.get("parallel", False))
    for deploy in deployments:
        runner.add_deployment(deploy)

    logger.info("Starting optimization loop...")
    try:
        while True:
            runner.run_once()
            interval = config.get("defaults", {}).get("interval", 30)
            time.sleep(interval)
    except KeyboardInterrupt:
        logger.info("Stopping...")
        runner.stop()


def main():
    parser = argparse.ArgumentParser(description="HMRO - Resource Optimizer")
    parser.add_argument("deployment", nargs="?", help="Deployment name to optimize")
    parser.add_argument("--config", "-c", help="Path to YAML configuration file")
    parser.add_argument("--namespace", default="default", help="Kubernetes namespace")
    parser.add_argument("--interval", type=int, default=30, help="Loop interval in seconds")
    parser.add_argument("--simulation", action="store_true", help="Run without actual scaling")
    args = parser.parse_args()

    if args.config:
        run_from_config(args.config, args.simulation)
    elif args.deployment:
        run_single(args)
    else:
        parser.error("Either deployment name or --config is required")


if __name__ == "__main__":
    main()
