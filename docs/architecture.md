# MLOps Architecture Design Document

> **Instructions:** Complete each section below as you implement Milestones 1–4. Replace all `<!-- TODO: ... -->` placeholders with your concrete implementation choices, model comparison results, and Grafana evidence.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`)
- **Rolling Features Implemented:**

| Feature | Definition | Window |
| :--- | :--- | :--- |
| `avg_daily_hours_7d` | Mean of `daily_hours` | `rowsBetween(-6, 0)` |
| `avg_daily_hours_30d` | Mean of `daily_hours` | `rowsBetween(-29, 0)` |
| `overtime_days_7d` | Number of days with `daily_hours > 9.0` | `rowsBetween(-6, 0)` |
| `weekend_work_days_30d` | Sum of `is_weekend_work` | `rowsBetween(-29, 0)` |
| `avg_billable_ratio_30d` | Mean of `billable_ratio` | `rowsBetween(-29, 0)` |

### Rolling windows and leakage prevention

Windows are partitioned by `emp_id` and ordered by `event_timestamp`. Each window ends at the
current row (`0`), so it contains only the current day and earlier days. We assume features are
computed at the end of the day, once that day's hours are known.

`rowsBetween` counts rows, not calendar days. The two are equivalent here because `T0` contains
exactly one row per employee per day with no gaps. With missing days, a time-based `rangeBetween`
would be needed. At the start of an employee's history, the window uses only the days available.

The target `churned_within_30d` is dropped before the features are written and is not part of the
`FeatureView`.

### Feast configuration

- **Entity:** `emp_id` identifies the employee and is used as the join key.
- **`timestamp_field` (`event_timestamp`):** the day the feature values describe.
- **`created_timestamp_column` (`created_timestamp`):** when the row was computed. If several rows
  share the same entity and event timestamp, Feast uses the most recently created one.
- **TTL:** 365 days. Older feature values are not returned.

### Point-in-time joins

For each `(emp_id, event_timestamp)` pair, `store.get_historical_features()` returns the latest
feature row whose timestamp is not later than the requested one and is within the TTL. A training
row dated 10 March therefore never receives values from 11 March or later.

### Verification

- The offline table contains 211,051 rows for 1,200 employees, with no duplicates or nulls.
- Rolling features match an independent pandas recalculation.
- A sample of 500 historical lookups returned the expected values with no nulls.
- Redis contains 1,200 employees, and all 18 features match their latest offline values.

**Known limitation:** the Feast file-based join is memory-intensive. A join over 15-day batches of
`T0` ran out of memory with about 4 GB allocated to Docker, so Milestone 2 needs more memory or
smaller batches.

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

<!-- TODO: Summarize your model comparison from `notebooks/sandbox.ipynb` and your automated promotion rule in `src/02_train_model.py`. -->

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| LightGBM (Challenger) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

- **Promotion Gate Logic:** <!-- TODO: Describe which metric decides promotion and how MlflowClient handles missing initial @champion -->

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

<!-- TODO: Document your findings when comparing T0 vs T1_normal and T0 vs T2_drift:
1. Observed PSI values, drifted feature share, and missing-value ratios for T1 vs T2.
2. Why `03_batch_inference.py` still succeeds without throwing an exception on T2, yet produces shifted predictions.
3. Recommended remediation steps (upstream DQ gate, retraining vs fixing upstream pipeline).
-->

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| `T2_drift` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

### Grafana Dashboard Screenshots

<!-- TODO: Save compressed PNG screenshots under `docs/images/` and link them below. -->
- **Healthy Batch (`T1_normal`):** `<!-- TODO: add screenshot link -->`
- **Drift & DQ Alert (`T2_drift`):** `<!-- TODO: add screenshot link -->`
