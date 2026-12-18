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

### Data and temporal split

Training features are loaded with `FeatureStore.get_historical_features()` in batches of 10,000
rows to limit memory use. The data is split by time, never randomly:

| Part | Period | Rows | Positives |
| :--- | :--- | ---: | ---: |
| Training | before `2026-05-15` | 158,434 | 2,246 (1.42%) |
| Validation | from `2026-05-15` | 52,617 | 1,016 (1.93%) |

The last 30 days of the training period are used to choose the decision threshold with the highest
business profit. The model is then retrained on the full training period, so validation data does
not influence the threshold.

### Model comparison

Both models use the same 18 features, median imputation, scaling, one-hot encoding and balanced
class weights. The results below come from `src/02_train_model.py`.

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | 0.858 | 0.218 | 684,000 | Yes (v1) |
| LightGBM (Challenger) | `2026-05-15` | 0.824 | 0.203 | 666,000 | No |

Business profit is `TP * 13,000 - FP * 2,000`. Accuracy is not used because a model predicting that
nobody leaves would be about 98% accurate and still useless.

The script promotes Logistic Regression because it had the higher profit in the scripted run. The
gap is small, so we also checked stability in `sandbox.ipynb`. Across 14 combinations of random seed
and row order, LightGBM profit ranged from 8,000 to 1,568,000 EUR (median 879,500 EUR) and exceeded
Logistic Regression in 9 of them. Profit alone therefore does not prove that Logistic Regression is
better. We still consider it the safer champion: its result does not depend on seed or row order,
it has a higher ROC-AUC, and it outperformed LightGBM in all 14 cases when training ended on
14 April.

### Promotion gate logic

- **Deciding metric:** business profit on the validation period.
- **Candidate selection:** the script trains both models and selects the more profitable one.
- **Missing champion:** if the registered model or the alias does not exist, the best candidate is
  registered and receives `@champion`.
- **Existing champion:** the champion is loaded from the registry and re-evaluated on the same
  validation data. The challenger is registered and the alias moved only if its profit is strictly
  higher. A tie keeps the current champion.
- **Verification:** the first run promoted version 1. A second run produced the same profit and
  correctly kept the existing champion.

The decision threshold (`0.82`) is stored inside the registered model, so batch inference can call
`predict()` without knowing any training details.

### Limitations

- Profit is counted per employee-day, not per employee. It is suitable for comparing models but is
  not a forecast of real savings.
- Labels look 30 days ahead, so training rows just before the cutoff contain outcomes that would not
  yet be known in production. When training ended on 14 April, profit dropped to 216,000 EUR for
  Logistic Regression and to between -575,000 and 191,000 EUR for LightGBM.
- The same validation period is used to compare the models and to report results, so the reported numbers may be slightly optimistic.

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
