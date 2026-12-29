# Operations Runbook

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
make build-features

# Milestone 2: Train & register @champion model in MLflow
make train

# Milestone 3: Score T1_normal and T2_drift via models:/corptech_employee_churn@champion
make infer

# Milestone 4: Run Evidently AI drift checks -> Prometheus Pushgateway & Postgres
make monitor
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`.)*

---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` *(host port set by `MLFLOW_PORT` in `.env`)* | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### Port conflicts

- **MLflow:** the server always listens on port `5000` inside Docker. If port `5000` is already
  taken on the host, which is common on macOS, set `MLFLOW_PORT=5001` in `.env` and open
  `http://localhost:5001`. Do not change the container port in `docker-compose.yml`.
- **Postgres:** set `POSTGRES_PORT=5433` in `.env` if port `5432` is already in use. Containers
  still connect to `postgres:5432`.
- **MLflow returns `403 Invalid Host header`:** add the host and port to
  `MLFLOW_SERVER_ALLOWED_HOSTS` in `docker-compose.yml`, then recreate the containers:
  ```bash
  docker compose up -d --force-recreate mlflow spark-jupyter
  ```

### Stopping and restarting

```bash
docker compose stop     # keeps the data, model registry and images
docker compose start    # starts the same containers again without a build
```

Do not use `docker compose down -v`. It deletes the MLflow database, the registered model and the
MinIO data. Pushgateway is empty after a restart, so run `make monitor` again to restore the metrics.

### Memory

- Allocate at least 8 GB of memory to Docker. Large Feast joins ran out of memory with about 4 GB.
- `src/02_train_model.py` reads features in batches of 10,000 rows. Lower `FEAST_BATCH_ROWS` if
  memory is still insufficient, and shut down unused Jupyter kernels.

### Feast registry

- The registry is stored in MinIO as `s3://feast-offline/registry/registry.db`.
- If a feature view is missing, run `make build-features`. It can be repeated safely because it
  overwrites the offline features and refreshes Redis.
- To list the registered feature views:
  ```bash
  docker compose exec -T spark-jupyter feast -c feature_repo feature-views list
  ```

### Responding to drift alerts

1. Open Grafana and identify the affected batch and the features with the highest PSI.
2. Open the matching HTML report in `reports/` and compare the distributions.
3. Decide whether the change is expected. `tenure_years` and `months_since_promotion` grow naturally.
4. If the data is incorrect, do not use the predictions. Fix the source, reload the batch, and run
   `make infer` and `make monitor` again.
5. Retrain with `make train` only after the data has been verified and the change is real.

### Clearing old alerts

Pushgateway keeps the last values of each batch, so an alert stays active until the batch is
evaluated again or its values are removed. Grafana evaluates the rules every 10 seconds. To remove
one batch:

```bash
curl -X DELETE http://localhost:9091/metrics/job/corptech_churn_drift/batch/T2_drift
```

This does not delete the audit history in Postgres. Pushgateway values are lost when its container
is recreated, and `make monitor` restores them.
