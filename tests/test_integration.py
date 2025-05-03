"""Integration test script.

Run with: python -m tests.test_integration
Requires running Prometheus and Kubernetes cluster.
"""

import json
from datetime import datetime

from optimizer.actuators import KubernetesActuator
from optimizer.algorithms import RuleBasedOptimizer
from optimizer.collectors import PrometheusCollector


def run_integration_test(prometheus_url="http://localhost:9091", namespace="hmro"):
    """Run full integration test and return results."""
    results = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "tests": [],
        "passed": 0,
        "failed": 0,
    }

    # Test 1: Collector
    try:
        collector = PrometheusCollector(url=prometheus_url)
        cpu = collector.get_cpu_usage()
        memory = collector.get_memory_usage()
        test_passed = cpu is not None and memory is not None
        results["tests"].append(
            {"name": "collector", "passed": test_passed, "data": {"cpu": cpu, "memory": memory}}
        )
        results["passed" if test_passed else "failed"] += 1
    except Exception as e:
        results["tests"].append({"name": "collector", "passed": False, "error": str(e)})
        results["failed"] += 1

    # Test 2: Algorithm
    try:
        algo = RuleBasedOptimizer()
        decisions = [algo.decide(5, 10, 3), algo.decide(85, 60, 2), algo.decide(50, 40, 3)]
        test_passed = (
            decisions[0]["action"] == "scale_down"
            and decisions[1]["action"] == "scale_up"
            and decisions[2]["action"] == "no_action"
        )
        results["tests"].append(
            {"name": "algorithm", "passed": test_passed, "data": {"decisions": decisions}}
        )
        results["passed" if test_passed else "failed"] += 1
    except Exception as e:
        results["tests"].append({"name": "algorithm", "passed": False, "error": str(e)})
        results["failed"] += 1

    # Test 3: Actuator
    try:
        actuator = KubernetesActuator(namespace=namespace)
        exists = actuator.deployment_exists("test-microservice")
        replicas = actuator.get_replicas("test-microservice")
        test_passed = exists and replicas is not None
        results["tests"].append(
            {
                "name": "actuator",
                "passed": test_passed,
                "data": {"deployment_exists": exists, "replicas": replicas},
            }
        )
        results["passed" if test_passed else "failed"] += 1
    except Exception as e:
        results["tests"].append({"name": "actuator", "passed": False, "error": str(e)})
        results["failed"] += 1

    # Test 4: Full loop
    try:
        cpu = collector.get_cpu_usage()
        memory = collector.get_memory_usage()
        replicas = actuator.get_replicas("test-microservice")
        decision = algo.decide(cpu, memory, replicas)
        test_passed = decision is not None and "action" in decision
        results["tests"].append(
            {
                "name": "full_loop",
                "passed": test_passed,
                "data": {
                    "metrics": {"cpu": cpu, "memory": memory, "replicas": replicas},
                    "decision": decision,
                },
            }
        )
        results["passed" if test_passed else "failed"] += 1
    except Exception as e:
        results["tests"].append({"name": "full_loop", "passed": False, "error": str(e)})
        results["failed"] += 1

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prometheus-url", default="http://localhost:9091")
    parser.add_argument("--namespace", default="hmro")
    parser.add_argument("--output", help="Save results to file")
    args = parser.parse_args()

    results = run_integration_test(args.prometheus_url, args.namespace)

    print("\nIntegration Test Results")
    print("========================")
    print(f"Passed: {results['passed']}, Failed: {results['failed']}")
    for test in results["tests"]:
        status = "PASS" if test["passed"] else "FAIL"
        print(f"  [{status}] {test['name']}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")
