"""Shared, leak-free rolling feature logic (reused by Milestone 1 and Milestone 3)."""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

ENTITY_KEY = "emp_id"
TIMESTAMP_COL = "event_timestamp"
CREATED_TIMESTAMP_COL = "created_timestamp"
OVERTIME_THRESHOLD_HOURS = 9.0

ROLLING_FEATURES = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]

PROFILE_FEATURES = [
    "department",
    "seniority_level",
    "work_mode",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]

ALL_FEATURES = ROLLING_FEATURES + PROFILE_FEATURES


def add_rolling_features(df: DataFrame) -> DataFrame:
    """Add 7d/30d rolling features per employee using only the current and past rows.

    Each row is one employee-day, so `rowsBetween(-6, 0)` = current day + 6 previous days
    and `rowsBetween(-29, 0)` = current day + 29 previous days. The upper bound is always 0,
    so no future information leaks into a row.
    """
    base = Window.partitionBy(ENTITY_KEY).orderBy(TIMESTAMP_COL)
    w7 = base.rowsBetween(-6, 0)
    w30 = base.rowsBetween(-29, 0)

    is_overtime = (F.col("daily_hours") > OVERTIME_THRESHOLD_HOURS).cast("int")

    return (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(w7))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(w30))
        .withColumn("overtime_days_7d", F.sum(is_overtime).over(w7).cast("long"))
        .withColumn("weekend_work_days_30d", F.sum(F.col("is_weekend_work")).over(w30).cast("long"))
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(w30))
        .withColumn(CREATED_TIMESTAMP_COL, F.current_timestamp())
    )


def select_feature_columns(df: DataFrame) -> DataFrame:
    """Keep entity key, timestamps and all Feast features (drops the label and helpers)."""
    return df.select(ENTITY_KEY, TIMESTAMP_COL, CREATED_TIMESTAMP_COL, *ALL_FEATURES)
