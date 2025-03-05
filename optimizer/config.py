"""Default configuration for the optimizer."""

from typing import Final

# Scaling thresholds
DEFAULT_CPU_UPPER: Final[int] = 80
DEFAULT_CPU_LOWER: Final[int] = 20
DEFAULT_MEMORY_UPPER: Final[int] = 85
DEFAULT_MEMORY_LOWER: Final[int] = 25

# Replica limits
MIN_REPLICAS: Final[int] = 1
MAX_REPLICAS: Final[int] = 10

# ML predictor defaults
DEFAULT_WINDOW_SIZE: Final[int] = 10
MIN_TRAINING_SAMPLES: Final[int] = 10
DEFAULT_N_ESTIMATORS: Final[int] = 50
DEFAULT_RANDOM_STATE: Final[int] = 42

# Optimization loop
DEFAULT_LOOP_INTERVAL: Final[int] = 30
DEFAULT_COOLDOWN_SECONDS: Final[int] = 60

# Prometheus defaults
DEFAULT_PROMETHEUS_URL: Final[str] = "http://localhost:9090"
DEFAULT_TIMEOUT: Final[int] = 10

# Resource limits for percentage calculation
DEFAULT_CPU_LIMIT: Final[float] = 1.0  # cores
DEFAULT_MEMORY_LIMIT_MB: Final[int] = 512

# Kubernetes
DEFAULT_NAMESPACE: Final[str] = "hmro"
