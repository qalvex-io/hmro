#!/usr/bin/env python3
"""Load generator for HMRO demo."""

import argparse
import contextlib
import random
import time

import requests


def generate_load(api_url: str, rps: int, duration: int):
    """Generate load against the API.

    Args:
        api_url: Base URL of the API
        rps: Requests per second
        duration: Duration in seconds
    """
    interval = 1.0 / rps
    end_time = time.time() + duration
    request_count = 0
    error_count = 0

    print(f"Generating {rps} RPS for {duration}s against {api_url}")

    while time.time() < end_time:
        start = time.time()
        try:
            requests.get(f"{api_url}/api/data", timeout=5)
            request_count += 1
        except requests.RequestException:
            error_count += 1

        elapsed = time.time() - start
        if elapsed < interval:
            time.sleep(interval - elapsed)

    print(f"Done. Requests: {request_count}, Errors: {error_count}")


def spike_load(api_url: str, duration: int):
    """Generate spiky load pattern.

    Args:
        api_url: Base URL of the API
        duration: Duration in seconds
    """
    end_time = time.time() + duration
    print(f"Generating spiky load for {duration}s")

    while time.time() < end_time:
        # Random spike
        rps = random.choice([5, 10, 50, 100])
        spike_duration = random.randint(5, 15)

        # Set load level
        level = "low" if rps < 20 else ("medium" if rps < 60 else "high")
        with contextlib.suppress(requests.RequestException):
            requests.get(f"{api_url}/api/load/{level}", timeout=5)

        print(f"Spike: {rps} RPS for {spike_duration}s ({level})")
        generate_load(api_url, rps, min(spike_duration, int(end_time - time.time())))


def main():
    parser = argparse.ArgumentParser(description="Load generator for HMRO demo")
    parser.add_argument("--url", default="http://localhost:5050", help="API base URL")
    parser.add_argument("--rps", type=int, default=10, help="Requests per second")
    parser.add_argument("--duration", type=int, default=60, help="Duration in seconds")
    parser.add_argument("--spike", action="store_true", help="Generate spiky load")
    args = parser.parse_args()

    if args.spike:
        spike_load(args.url, args.duration)
    else:
        generate_load(args.url, args.rps, args.duration)


if __name__ == "__main__":
    main()
