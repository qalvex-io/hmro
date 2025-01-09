"""Default configuration for the optimizer."""

# Scaling thresholds
DEFAULT_CPU_UPPER = 80
DEFAULT_CPU_LOWER = 20
DEFAULT_MEMORY_UPPER = 85
DEFAULT_MEMORY_LOWER = 25

# Replica limits
MIN_REPLICAS = 1
MAX_REPLICAS = 10

# Prometheus defaults
DEFAULT_PROMETHEUS_URL = "http://localhost:9090"
DEFAULT_TIMEOUT = 10

# Resource limits for percentage calculation
DEFAULT_CPU_LIMIT = 1.0  # cores
DEFAULT_MEMORY_LIMIT_MB = 512

# Kubernetes
DEFAULT_NAMESPACE = "hmro"
