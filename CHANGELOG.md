# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
