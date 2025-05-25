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

# LSTM predictor (tuned on Alibaba traces)
LSTM_HIDDEN_SIZE: Final[int] = 32
LSTM_NUM_LAYERS: Final[int] = 1
LSTM_EPOCHS: Final[int] = 30
LSTM_LEARNING_RATE: Final[float] = 0.001
LSTM_PATIENCE: Final[int] = 5

# Ensemble predictor weights (tuned on Alibaba/Google traces)
ENSEMBLE_WEIGHT_LINEAR: Final[float] = 1.0
ENSEMBLE_WEIGHT_RF: Final[float] = 1.5
ENSEMBLE_WEIGHT_ARIMA: Final[float] = 1.5
ENSEMBLE_WEIGHT_LSTM: Final[float] = 0.5

# Hybrid optimizer
DEFAULT_ML_WEIGHT: Final[float] = 0.6
ADAPTIVE_ERROR_WINDOW: Final[int] = 10
ADAPTIVE_HIGH_ERROR_THRESHOLD: Final[float] = 15.0
ADAPTIVE_LOW_ERROR_THRESHOLD: Final[float] = 5.0
ADAPTIVE_WEIGHT_STEP: Final[float] = 0.1
ADAPTIVE_WEIGHT_MIN: Final[float] = 0.2
ADAPTIVE_WEIGHT_MAX: Final[float] = 0.8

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
