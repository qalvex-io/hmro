#!/usr/bin/env python3
"""HMRO - Hybrid Microservice Resource Optimizer."""

import argparse
import logging

from optimizer.loop import OptimizationLoop

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def main():
    parser = argparse.ArgumentParser(description="HMRO - Resource Optimizer")
    parser.add_argument("deployment", help="Deployment name to optimize")
    parser.add_argument("--namespace", default="default", help="Kubernetes namespace")
    parser.add_argument("--interval", type=int, default=30, help="Loop interval in seconds")
    args = parser.parse_args()

    loop = OptimizationLoop(
        deployment_name=args.deployment,
        namespace=args.namespace,
        interval=args.interval,
    )
    loop.run()


if __name__ == "__main__":
    main()
