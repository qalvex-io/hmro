# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0] - 2025-08-14

Scientific foundation for dissertation experiments.

### Added

- **Statistical Analysis Module** (`experiments/stats.py`)
  - Paired t-test for method comparison
  - 95% confidence intervals
  - Formatted output with p-values

- **KEDA Simulator** (`optimizer/baselines/keda.py`)
  - Event-driven autoscaler baseline
  - Three scaling policies: gradual, aggressive, cautious
  - Faster cooldowns than HPA

- **Extended Datasets**
  - 48h Alibaba trace samples (node_4530, node_45098, node_36420)
  - 72h Google cluster samples (machine_21372228, machine_1578186404)

- **Reproducibility Runner** (`experiments/reproducibility_runner.py`)
  - Fixed seed experiments across all scenarios
  - Statistical comparison of HMRO vs baselines
  - JSON results with confidence intervals

- **Experiment Methodology** (`docs/experiment_methodology.md`)
  - Statistical analysis procedures
  - Reproducibility guidelines

### Changed

- Added `random_state` parameter to LSTM and ensemble predictors
- Integrated KEDA into benchmark suite
- Added scipy 1.16.1 dependency

### Predictor Benchmark Results

Extended dataset testing reveals predictor performance patterns:

| Dataset | Best Predictor | MAE | Notes |
|---------|---------------|-----|-------|
| Google 72h | RF | 0.01-0.07 | 10x better than 12h traces |
| Alibaba 48h | Linear/RF | 2.4-6.1 | Noisy data, LSTM unstable |

Key findings:
- Larger datasets significantly improve prediction accuracy
- LSTM requires 2000+ points to outperform simpler models
- RF consistently strong across dataset sizes
- Validates ensemble approach: no single predictor wins all scenarios

### Scaling Comparison Results

HMRO significantly reduces scaling operations vs baselines (p < 0.001):
- Spiky: 10 ops vs HPA 116, KEDA 140
- Daily: 1.4 ops vs HPA 18, KEDA 20
- Stable: 0 ops vs HPA 67, KEDA 87

## [0.13.0] - 2025-05-25

Adaptive ML for workload-aware prediction.

### Added

- **AdaptiveEnsemblePredictor**
  - Automatic weight adjustment based on workload type
  - Profiles for stable, spiky, trending, and seasonal patterns
  - Uses WorkloadClassifier for pattern detection
  - get_current_profile() method for debugging

- **ProactiveOptimizer adaptive mode**
  - New `adaptive=True` option to use AdaptiveEnsemblePredictor
  - Automatic predictor updates during optimization

- **Adaptive vs Fixed benchmark**
  - Comparison experiment for ensemble strategies
  - Results vary by pattern type

### Changed

- Extended WEIGHT_PROFILES with trending and seasonal patterns
- AdaptiveEnsemblePredictor now supports forecast() method

## [0.12.0] - 2025-05-17

Neural network predictor for time series forecasting.

### Added

- **LSTM Predictor**
  - PyTorch-based LSTM for time series prediction
  - Data normalization and early stopping
  - Multi-step forecast method for proactive scaling
  - Integration with EnsemblePredictor

- **Predictor Benchmark**
  - Comparison script for all predictors (Linear, RF, ARIMA, LSTM)
  - Tests on stable, spiky, and daily patterns
  - JSON results export

### Changed

- EnsemblePredictor.create_default() now includes LSTM when PyTorch available
- Added torch 2.7.0 dependency

### Notes

Benchmark results show LSTM performs best with large datasets and complex patterns.
On small datasets (200 points), simpler models like Linear often win.
In ensemble mode, LSTM contributes to prediction diversity.

## [0.11.5] - 2025-05-03

Test infrastructure improvements.

### Changed

- Reorganized tests into subpackages (optimizers/, predictors/, baselines/)
- Added shared test helpers and factories
- Replaced repetitive mocking with pytest fixtures
- Combined similar tests with parametrization
- Added `@pytest.mark.slow` marker for long-running tests

## [0.11.0] - 2025-04-26

Analytics and reporting module for metrics analysis.

### Added

- **Historical Analyzer**
  - Period-based statistics (mean, std, min, max)
  - Hourly and daily usage patterns
  - Batch data ingestion

- **Anomaly Detector**
  - Spike and drop detection using std deviation
  - Sustained high/low period detection
  - Configurable thresholds

- **Trend Analyzer**
  - Linear regression-based trend detection
  - Direction classification (increasing, decreasing, stable)
  - Moving average calculation

- **Report Generator**
  - HTML reports with Bootstrap styling
  - JSON export for programmatic access
  - Human-readable date formatting

### Fixed

- Added missing ruff dependency to requirements

## [0.10.0] - 2025-04-20

Predictive scaling with time series forecasting.

### Added

- **ARIMA Predictor**
  - Time series forecasting using statsmodels ARIMA
  - Configurable (p,d,q) parameters
  - Multi-step ahead forecasting

- **Prophet Integration**
  - Optional Facebook Prophet support
  - Graceful fallback if not installed

- **Ensemble Predictor**
  - Weighted combination of multiple predictors
  - Dynamic predictor addition

- **Workload Classifier**
  - Pattern detection (stable, spiky, trending, cyclic)
  - Variance and trend analysis

- **Proactive Optimizer**
  - Forecast-based scaling decisions
  - Configurable forecast horizon

### Fixed

- **HybridOptimizer ML training**
  - ML component was not being trained
  - Now trains automatically when sufficient data collected
  - Fixes under-provisioning on gradual patterns (see v0.9.0 Known Issues)

## [0.9.0] - 2025-04-09

Baseline comparison framework for benchmarking optimizers.

### Added

- **HPA Simulator**
  - Kubernetes HPA algorithm implementation
  - Tolerance band to prevent oscillation
  - Separate cooldown periods for scale-up and scale-down

- **Threshold Scaler**
  - Simple threshold-based scaler without cooldowns
  - Immediate response to threshold violations

- **Comparison Metrics**
  - SLO violation tracking
  - Over/under provisioning scores
  - Cost estimation based on replica-hours

- **Load Scenarios**
  - Burst load pattern (sudden spike)
  - Ramp load pattern (gradual increase/decrease)

- **Benchmark Suite**
  - CLI for running comparisons across scenarios
  - Support for selective scenario execution
  - JSON output for result persistence

- **Visualization**
  - Bar charts for scaling operations
  - Average replicas comparison

### Known Issues

- HMRO under-provisions on gradual patterns (daily, ramp)
- ML component requires more samples to train effectively
- Burst handling identical to simple threshold scaler

## [0.8.0] - 2025-03-30

Local demo environment for testing and visualization.

### Added

- **Demo API**
  - Flask service with Prometheus metrics endpoint
  - Simulated CPU/memory metrics based on load level
  - Configurable load levels via REST API

- **Frontend**
  - Bootstrap dashboard with live metrics display
  - Load control buttons
  - Links to monitoring tools

- **Monitoring**
  - Prometheus v3.0.1 with pre-configured scrape targets
  - Grafana 11.5.2 with provisioned datasource and dashboard
  - cAdvisor v0.52.0 for container metrics

- **Load Generator**
  - Python script with constant and spiky load patterns
  - Configurable RPS and duration

- **Infrastructure**
  - docker-compose for single-command startup
  - Makefile with up/down/logs/load targets

## [0.7.0] - 2025-03-08

YAML configuration file support with per-deployment settings.

### Added

- **Configuration Loader**
  - YAML config file loading with PyYAML
  - Validation with descriptive error messages
  - Example config file (config.example.yaml)

- **Configuration Dataclasses**
  - PrometheusConfig for connection settings
  - DeploymentSettings for per-deployment thresholds and limits
  - OptimizerConfig as top-level container

- **Defaults System**
  - Global defaults section for common settings
  - Per-deployment overrides take precedence
  - All settings have sensible defaults from config.py

### Changed

- OptimizationLoop now accepts all config parameters
- main.py supports --config flag for file-based configuration
- Thresholds and replica limits configurable per deployment

## [0.6.0] - 2025-03-05

Main optimization loop with multi-deployment support.

### Added

- **Optimization Loop**
  - LoopState dataclass for tracking cycle state
  - Cooldown mechanism between scaling operations
  - Simulation mode for testing without actual scaling
  - Configurable interval and namespace parameters

- **Multi-Deployment Runner**
  - DeploymentConfig for per-deployment settings
  - Sequential and parallel execution modes
  - ThreadPoolExecutor for concurrent optimization

- **CLI Entry Point**
  - main.py with argparse for command-line usage
  - Support for --simulation, --interval, --namespace flags

### Changed

- Restructured loop.py with state tracking pattern

## [0.5.0] - 2025-02-23

Online learning predictors for adaptive optimization.

### Added

- **Online Predictors**
  - OnlinePredictor base class with learn_one/predict_one interface
  - RunningMeanPredictor using exponential moving average
  - RiverPredictor using river library for incremental learning
  - HybridPredictor combining static predictor with online error correction

- **Analysis Tools**
  - Jupyter notebook for experiment analysis
  - Seaborn integration for visualization

- **Experiment Improvements**
  - Online vs static predictor comparison
  - Multiple load scenarios (stable, spiky, daily)
  - Result saving with timestamps

### Changed

- Added river, pandas, statsmodels, seaborn, jupyter dependencies

## [0.4.1] - 2025-02-22

Code quality improvements and refactoring.

### Added

- **BaseOptimizer**
  - Abstract base class for all optimizers
  - Common scaling logic (`_try_scale_up`, `_try_scale_down`, `_no_action`)
  - Shared threshold parameters

- **Utilities**
  - `clamp()` function for experiments
  - `_clamp_percentage()` helper in PrometheusCollector

### Changed

- RuleBasedOptimizer and MLOptimizer now inherit from BaseOptimizer
- Extracted adaptive mode constants in HybridOptimizer
- Improved type hints throughout codebase
- Updated Python requirement to 3.13+
- Enhanced ruff/mypy configuration

### Fixed

- Redundant API call in KubernetesActuator.scale()
- Missing type annotations in loop.py

## [0.4.0] - 2025-02-19

Experiment framework for optimizer comparison.

### Added

- **Experiment Scripts**
  - Optimizer comparison (rule-based vs ML vs hybrid)
  - Threshold tuning experiment
  - Predictor evaluation script

- **Load Pattern Generators**
  - Stable load with noise
  - Spiky load with random peaks
  - Daily traffic pattern (sine wave)

- **Result Management**
  - JSON result saving with timestamps
  - Result aggregation across experiments
  - Batch experiment runner

- **Visualization**
  - Bar chart comparison plots
  - matplotlib integration

- **Development**
  - Makefile with common targets
  - pyproject.toml configuration

## [0.3.0] - 2025-02-04

Hybrid optimizer combining rule-based and ML approaches.

### Added

- **HybridOptimizer**
  - Combines rule-based and ML optimizer decisions
  - Configurable ML weight parameter (default 0.5)
  - Fallback to rule-based when ML not trained
  - Conflict resolution favoring safety

- **Adaptive Mode**
  - Tracks prediction errors over time
  - Automatically adjusts ML weight based on accuracy
  - Reduces weight when predictions are poor
  - Increases weight when predictions are accurate

- **Decision History**
  - Rule-based optimizer now records all decisions
  - Includes timestamps, metrics, and actions
  - `get_history()` method for analysis

### Changed

- Added `Final` type hints to config constants
- Improved logging throughout optimizer modules

### Fixed

- Kubernetes actuator tests failing due to incorrect exception mocking

## [0.2.0] - 2025-01-17

ML-based prediction for proactive scaling.

### Added

- **ML Predictors**
  - Base predictor interface for consistent API
  - LinearPredictor using sklearn LinearRegression
  - RandomForestPredictor with configurable n_estimators
  - Prediction caching to avoid redundant computations

- **MLOptimizer**
  - Wrapper class combining predictor with scaling logic
  - History tracking for incremental data collection
  - Auto-train when enough data is collected
  - Sliding window feature extraction

- **Evaluation**
  - MAE and RMSE metrics for predictor comparison
  - Spiky load pattern generator for testing
  - Experiment script comparing Linear vs RandomForest

### Changed

- Added numpy and scikit-learn dependencies

### Fixed

- Cache key collision when using array identity

## [0.1.0] - 2025-01-10

First working version (MVP) of the Hybrid Microservice Resource Optimizer.

### Added

- **Core Optimizer**
  - Rule-based optimizer with configurable CPU/memory thresholds
  - Main optimization loop with collect-decide-act cycle
  - Configurable scaling parameters (thresholds, cooldown, min/max replicas)

- **Metrics Collection**
  - Prometheus collector with retry logic and timeout handling
  - CPU and memory usage queries using container metrics
  - Flexible PromQL query support

- **Kubernetes Integration**
  - Deployment scaling actuator using kubernetes-client
  - Namespace-aware operations
  - Deployment existence validation before scaling

- **Infrastructure**
  - Sample Flask microservice with `/health` and `/metrics` endpoints
  - Docker and docker-compose setup for local development
  - Kubernetes manifests (deployment, service, namespace)
  - Prometheus deployment and configuration

- **Testing**
  - Unit tests for rule-based optimizer
  - Unit tests for Kubernetes actuator
  - Integration test script

- **Configuration**
  - Centralized config module with sensible defaults
  - Environment variable support via .env

### Notes

- Tested on local minikube cluster
- Default thresholds: scale up at 80% CPU, scale down at 20% CPU
- Cooldown period: 60 seconds between scaling operations
