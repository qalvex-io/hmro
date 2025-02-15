"""Compare different optimizer strategies."""

import random
from optimizer.algorithms import RuleBasedOptimizer, MLOptimizer, HybridOptimizer


def generate_load_pattern(length: int = 100) -> list[float]:
    """Generate synthetic CPU load pattern."""
    pattern = []
    base = 50.0
    for i in range(length):
        noise = random.gauss(0, 10)
        value = max(0, min(100, base + noise))
        pattern.append(value)
    return pattern


def run_comparison(load_pattern: list[float]) -> dict:
    """Run all optimizers on the same load pattern."""
    # TODO: implement actual comparison
    rule_based = RuleBasedOptimizer()
    ml = MLOptimizer()
    hybrid = HybridOptimizer()

    results = {}
    for cpu in load_pattern:
        # Just collect for now
        pass

    return results


def main():
    random.seed(42)
    pattern = generate_load_pattern(100)
    print(f"Generated {len(pattern)} data points")
    print(f"Sample: {pattern[:5]}")


if __name__ == "__main__":
    main()
