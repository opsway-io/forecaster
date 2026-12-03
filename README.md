# Opsway Forecaster

Anomaly detection and latency forecasting service for Opsway Monitoring, written in **Python 3.11+** with **FastAPI**, **scikit-learn (`IsolationForest`)**, **ClickHouse**, **MLflow**, and **Redis Streams**.

## Architecture

Forecaster runs as two components from the same container image:

1. **Training Worker (`src/worker.py`)** — Default Docker entrypoint. Consumes `TrainForecasterTask` messages from Redis Streams (consumer group `forecaster_group`, Watermill payload format with `monitor_id` and optional `team_id`). Supports standalone Redis and Redis Sentinel.
   - Queries the last 14 days of non-5xx checks from ClickHouse (`checks` table, minimum 50 samples).
   - Engineers `hour`, `day_of_week`, and 6 HTTP timing phases (`response_time`, `dns_lookup`, `tcp_connection`, `tls_handshake`, `server_processing`, `content_transfer`).
   - Trains an `IsolationForest` (`n_estimators=100`) and registers the model in MLflow (`Monitor_Anomaly_Detection` experiment) as `forecaster_team_{team_id}_monitor_{monitor_id}` (or `forecaster_monitor_{monitor_id}`).
2. **Prediction & Forecast API (`src/api.py`)** — FastAPI service on port `8000` called by `opsway-io/backend`.
   - Computes robust per-`(day_of_week, hour)` median/MAD/p95/p99 latency baselines (cached 5 minutes in memory).
   - Loads the latest registered MLflow model (falling back to an in-memory `IsolationForest` trained on ClickHouse data if MLflow is unavailable) and gates anomaly flags with practical significance thresholds.

### API Endpoints

| Endpoint | Description |
| --- | --- |
| `GET /health` | Health check (`{"status": "ok"}`) |
| `POST /predict` | Classify probe `timings[]` for a `monitor_id` (and optional `team_id`), returning `anomalies`, `predictions`, `upper_bounds`, and `lower_bounds`. |
| `POST /forecast` | Forecast expected latency and upper/lower bounds for requested `timestamps[]`. |

### Repository Layout

```text
.
├── src/
│   ├── api.py       # FastAPI server (POST /predict, POST /forecast, GET /health)
│   ├── worker.py    # Redis Streams training worker (default container CMD)
│   ├── train.py     # Feature engineering, IsolationForest training, MLflow registration
│   ├── predict.py   # Robust baseline profiles, model loading, anomaly gating
│   └── data.py      # Tenant-scoped ClickHouse queries
├── tests/           # Unit tests (anomaly classification, tenant isolation)
├── pyproject.toml   # uv / hatchling configuration (Python >=3.11,<3.15)
└── Dockerfile       # python:3.11-slim + uv image
```

## Configuration (Environment Variables)

| Category | Variables (Defaults) |
| --- | --- |
| **ClickHouse** | `CLICKHOUSE_HOST` (`localhost`), `CLICKHOUSE_PORT` (`8123`), `CLICKHOUSE_DB` (`opsway`), `CLICKHOUSE_USER` (`default`), `CLICKHOUSE_PASSWORD` |
| **Redis** | `REDIS_HOST` (`localhost`), `REDIS_PORT` (`6379`), `REDIS_PASSWORD`, `REDIS_SENTINEL_MODE` (`false`), `REDIS_MASTER_NAME` (`mymaster`) |
| **MLflow / S3** | `MLFLOW_TRACKING_URI` (`http://localhost:5000`), `MLFLOW_S3_ENDPOINT_URL`, `MLFLOW_HTTP_REQUEST_MAX_RETRIES`, `MLFLOW_HTTP_REQUEST_TIMEOUT` |
| **Anomaly Tuning** | `ANOMALY_CONTAMINATION` (`0.005`), `ANOMALY_SIGMA_MULTIPLIER` (`3.5`), `ANOMALY_MIN_RATIO` (`1.75`), `ANOMALY_MIN_DELTA_MS` (`150.0`), `ANOMALY_MIN_RESPONSE_MS` (`250.0`), `ANOMALY_EXTREME_UPPER_MULTIPLIER` (`1.5`), `ANOMALY_EXTREME_BASELINE_MULTIPLIER` (`3.0`), `ANOMALY_MIN_BUCKET_SAMPLES` (`10`) |

## Local Development & Testing

Requires **Python 3.11+** and **[`uv`](https://docs.astral.sh/uv/)**.

```bash
# Install dependencies
uv sync

# Run the FastAPI server
PYTHONPATH=src uv run uvicorn src.api:app --host 0.0.0.0 --port 8000

# Run the Redis Streams training worker
uv run python src/worker.py

# Run tests
uv run pytest
```

## CI/CD & Deployment

- **Release CI** (`.github/workflows/release.yaml`): Builds and pushes `naueramant/opsway-forecaster` via `arc-runner-set`.
- **Deployment**: Managed via Flux CD in [`opsway-io/cluster`](https://github.com/opsway-io/cluster) (`apps/forecaster/`, running both `forecaster-api` and `forecaster-worker` in the `backend` namespace).
