# HMRO Demo

Local demo environment for testing HMRO.

## Quick Start

```bash
# Start all services
make up

# View logs
make logs

# Stop services
make down
```

## Services

| Service | URL | Description |
|---------|-----|-------------|
| Frontend | http://localhost:8081 | Dashboard UI |
| API | http://localhost:5050 | Demo API with metrics |
| Prometheus | http://localhost:9091 | Metrics storage |
| Grafana | http://localhost:3000 | Dashboards (admin/admin) |
| cAdvisor | http://localhost:8080 | Container metrics |

## Load Testing

```bash
# Spiky load pattern (2 min)
make load

# Light constant load
make load-light

# Heavy constant load
make load-heavy
```

## Manual Load Control

Set load level via API:

```bash
curl http://localhost:5050/api/load/low
curl http://localhost:5050/api/load/medium
curl http://localhost:5050/api/load/high
```
