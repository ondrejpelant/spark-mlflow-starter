"""Feast Feature Store definitions for CorpTech Employee Churn (Milestone 1).

TODO (Student Deliverable):
1. Define the `emp_id` `Entity` (`join_keys=["emp_id"]`).
2. Define a `FileSource` pointing to `OFFLINE_FEATURES_URI` in MinIO:
   - `timestamp_field="event_timestamp"`
   - `created_timestamp_column="created_timestamp"`
   - `s3_endpoint_override=S3_ENDPOINT_URL`
3. Define a `FeatureView` (`name="employee_churn_features"`, `online=True`) exposing:
   - Rolling 7d and 30d behavioral features (`avg_daily_hours_7d`, `avg_daily_hours_30d`,
     `overtime_days_7d`, `weekend_work_days_30d`, `avg_billable_ratio_30d`)
   - Profile & survey attributes (`department`, `seniority_level`, `work_mode`,
     `compa_ratio`, `tenure_years`, `months_since_promotion`, `distance_km`,
     `daily_hours`, `enps_score`, `work_life_balance`, `compensation_fairness`,
     `manager_support`, `career_growth`)
4. Apply your definitions with `feast -c feature_repo apply` after building features.
"""

from __future__ import annotations

import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64, String

OFFLINE_FEATURES_URI = "s3://feast-offline/features/employee_churn_features.parquet"
S3_ENDPOINT_URL = os.getenv("FEAST_S3_ENDPOINT_URL", "http://minio:9000")
DEFAULT_FEATURE_TTL = timedelta(days=365)

FEATURE_VIEW_NAME = "employee_churn_features"

# Leak-free rolling windows computed in src/01_build_features.py
# (current day + 6 / 29 previous rows per emp_id, never future rows).
ROLLING_FEATURES: dict[str, object] = {
    "avg_daily_hours_7d": Float64,
    "avg_daily_hours_30d": Float64,
    "overtime_days_7d": Int64,
    "weekend_work_days_30d": Int64,
    "avg_billable_ratio_30d": Float64,
}

# Daily profile & survey attributes passed through from the raw snapshot.
PROFILE_FEATURES: dict[str, object] = {
    "department": String,
    "seniority_level": String,
    "work_mode": String,
    "compa_ratio": Float64,
    "tenure_years": Float64,
    "months_since_promotion": Float64,
    "distance_km": Float64,
    "daily_hours": Float64,
    "enps_score": Float64,
    "work_life_balance": Float64,
    "compensation_fairness": Float64,
    "manager_support": Float64,
    "career_growth": Float64,
}

FEATURE_NAMES: list[str] = [*ROLLING_FEATURES, *PROFILE_FEATURES]

employee = Entity(
    name="emp_id",
    join_keys=["emp_id"],
    value_type=ValueType.STRING,
    description="CorpTech employee identifier (EMP_0001 ... EMP_1200).",
)

employee_features_source = FileSource(
    name="employee_churn_features_source",
    path=OFFLINE_FEATURES_URI,
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    s3_endpoint_override=S3_ENDPOINT_URL,
)

employee_churn_features = FeatureView(
    name=FEATURE_VIEW_NAME,
    entities=[employee],
    ttl=DEFAULT_FEATURE_TTL,
    schema=[
        Field(name=name, dtype=dtype)
        for name, dtype in {**ROLLING_FEATURES, **PROFILE_FEATURES}.items()
    ],
    online=True,
    source=employee_features_source,
    tags={"team": "corptech-mlops", "milestone": "1"},
)
