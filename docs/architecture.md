# MLOps Architecture Design Document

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
Logistic Regression in 9 of them. This also explains why the LightGBM run logged from the notebook
shows 1,355,000 EUR and the scripted run 666,000 EUR: the settings and seed are the same, but the
script sorts the rows by employee and date. Profit alone therefore does not prove that Logistic
Regression is better. We still consider it the safer champion: its result does not depend on seed or
row order, it has a higher ROC-AUC, and it outperformed LightGBM in all 14 cases when training ended
on 14 April.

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

### Batch inference

`src/03_batch_inference.py` loads the model only from `models:/corptech_employee_churn@champion`
and reads the required columns from the model signature. Rolling features are computed from the
incoming batch only, so the first days of a batch use a shorter history than in training.

| Batch | Rows | Flagged rows | Flagged employees |
| :--- | ---: | ---: | ---: |
| `T1_normal` | 20,781 | 893 | 70 |
| `T2_drift` | 20,781 | 2,038 | 173 |

### Monitoring setup

Each batch is compared with the training dataset `T0`, scored by the same model version. Evidently
calculates PSI for 11 input features and `prediction_proba`. A column counts as drifted when its PSI
is at least 0.1.

| Alert | Condition |
| :--- | :--- |
| Dataset Drift Detected | At least 30% of monitored columns drifted, or prediction PSI is at least 0.2 |
| Upstream eNPS Missing Values Spike | More than 5% of `enps_score` values are missing |

### Results

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | No | 16.7% (2 of 12) | 0.012 | 0.0% | 5.28 | 0.282 |
| `T2_drift` | Yes | 33.3% (4 of 12) | 0.184 | 15.0% | 7.40 | 0.405 |

| Feature PSI | `T1_normal` | `T2_drift` |
| :--- | ---: | ---: |
| `daily_hours` | 0.004 | 4.411 |
| `months_since_promotion` | 0.705 | 0.705 |
| `tenure_years` | 0.233 | 0.233 |
| `enps_score` | 0.010 | 0.011 |

**T1 is healthy.** Only `months_since_promotion` and `tenure_years` drifted. Both grow naturally with
time, so no action is needed.

**T2 has two separate data problems**, described below.

### Incident diagnosis

1. **Inflated working hours.** `T2` covers the same employees as `T1`, and its non-zero `daily_hours`
   values are exactly 1.4 times higher, while zero-hour days remain zero. Real behaviour would not
   change by an identical factor for everyone, which points to a systematic upstream error, such as
   a wrong unit or conversion in the timesheet pipeline.
2. **Missing survey scores.** 15% of `enps_score` values are missing, at a similar rate in all
   departments and on all days. This suggests a general failure in survey ingestion rather than a
   problem in one team.

**Main cause of the shifted predictions:** replacing only the hours-based features with the correct
`T1` values reduced the flagged rows from 2,038 to 844, close to the 893 in `T1`. Restoring only
`enps_score` left 2,110 flagged rows. The additional alerts were therefore caused by the working
hours, not by the missing survey scores.

### Why inference does not fail

The batch still has the expected columns and data types, so no exception is raised. Missing
`enps_score` values are filled with the training median, and inflated hours are valid numbers. The
model therefore returns plausible but misleading predictions. This silent failure is why
monitoring is needed in addition to error handling.

PSI alone would also miss the survey problem, because the remaining `enps_score` values keep almost
the same distribution. The separate missing-value check is essential.

### Recommended remediation

1. Do not act on the `T2` predictions, because most additional flags come from incorrect data.
2. Fix the timesheet and survey pipelines, reload the batch and score it again.
3. Add a data quality gate before inference that rejects a batch when more than 5% of `enps_score`
   values are missing or when average working hours change sharply.
4. Do not retrain on `T2`, because the model would learn from incorrect data. Retrain only if the
   drift remains after the data has been verified.

### Limitations

- The drift alert for `T2` is close to its threshold (33.3% against 30%). With all 16 raw input
  features monitored instead, the share would be 18.8% and, with a prediction PSI of 0.184, this
  alert would not fire. The result depends on the selected columns, so an additional alert for a
  very high PSI of a single feature would be more robust.
- Drift shows that data has changed, not that predictions are wrong. Actual model quality can be
  measured only after the 30-day outcomes are known.

### Grafana Dashboard Screenshots

All screenshots come from the runs of 29 December 2026. Grafana and MLflow show local time (CET),
while `psql` prints UTC.

**Healthy batch (`T1_normal`):** the status is STABLE and no alert is firing.

![Grafana dashboard for T1](images/grafana_t1_dashboard.png)

![Alert rules for T1](images/grafana_t1_alerts.png)

**Drift and data quality alerts (`T2_drift`):** the status is DRIFT ALERT and both alerts are firing.

![Grafana dashboard for T2](images/grafana_t2_dashboard.png)

![Alert rules for T2](images/grafana_t2_alerts.png)

### Other evidence

| Evidence | Screenshot |
| :--- | :--- |
| Evidently report for `T2_drift` | [evidently_t2.png](images/evidently_t2.png) |
| Pushgateway metrics | [pushgateway.png](images/pushgateway.png) |
| Postgres audit table `drift_runs` | [postgres_drift_runs.png](images/postgres_drift_runs.png) |
| Feast tables in MinIO | [minio1.png](images/minio1.png), [minio2.png](images/minio2.png) |
| Feast feature view and Redis size | [feast_redis.png](images/feast_redis.png) |
| Feature build and online lookup | [make_build_features.png](images/make_build_features.png) |
| MLflow runs and champion | [mlflow_runs.png](images/mlflow_runs.png), [mlflow_run_detail.png](images/mlflow_run_detail.png), [mlflow_champion.png](images/mlflow_champion.png) |
| Feature importance | [feature_importance.png](images/feature_importance.png) |
| Training output and champion gate | [make_train.png](images/make_train.png) |
| Tests, lint and CI | [make_test.png](images/make_test.png), [make_lint.png](images/make_lint.png), [github_ci.png](images/github_ci.png) |
| Running services and data splits | [docker_ps1.png](images/docker_ps1.png), [docker_ps2.png](images/docker_ps2.png) |
