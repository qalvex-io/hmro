"""Demo API service for HMRO demonstration."""

import random
import time

from flask import Flask, Response, jsonify
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

app = Flask(__name__)

# Metrics
REQUEST_COUNT = Counter("api_requests_total", "Total API requests", ["endpoint"])
REQUEST_LATENCY = Histogram("api_request_latency_seconds", "Request latency", ["endpoint"])
ACTIVE_REQUESTS = Gauge("api_active_requests", "Currently active requests")
CPU_USAGE = Gauge("api_cpu_usage_percent", "Simulated CPU usage")
MEMORY_USAGE = Gauge("api_memory_usage_percent", "Simulated memory usage")

# Simulated load state
_load_multiplier = 1.0


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy"})


@app.route("/api/data")
def get_data():
    """Simulate API endpoint with variable latency."""
    REQUEST_COUNT.labels(endpoint="/api/data").inc()
    ACTIVE_REQUESTS.inc()

    try:
        # Simulate processing with variable latency based on load
        latency = random.uniform(0.01, 0.1) * _load_multiplier
        with REQUEST_LATENCY.labels(endpoint="/api/data").time():
            time.sleep(latency)

        return jsonify({
            "data": [random.randint(1, 100) for _ in range(10)],
            "timestamp": time.time(),
        })
    finally:
        ACTIVE_REQUESTS.dec()


@app.route("/api/load/<level>")
def set_load(level):
    """Set simulated load level (low, medium, high)."""
    global _load_multiplier
    levels = {"low": 0.5, "medium": 1.0, "high": 3.0}
    _load_multiplier = levels.get(level, 1.0)

    # Update simulated resource usage
    CPU_USAGE.set(min(95, 20 + _load_multiplier * 25 + random.uniform(-5, 5)))
    MEMORY_USAGE.set(min(90, 30 + _load_multiplier * 15 + random.uniform(-3, 3)))

    return jsonify({"load": level, "multiplier": _load_multiplier})


@app.route("/metrics")
def metrics():
    """Prometheus metrics endpoint."""
    # Update simulated metrics
    CPU_USAGE.set(min(95, 20 + _load_multiplier * 25 + random.uniform(-5, 5)))
    MEMORY_USAGE.set(min(90, 30 + _load_multiplier * 15 + random.uniform(-3, 3)))
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050)
