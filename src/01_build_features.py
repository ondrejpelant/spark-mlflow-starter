"""Milestone 1: PySpark feature engineering & Feast offline/online materialization.

Steps:
1. Read the raw T0 Parquet dataset with PySpark.
2. Compute rolling 7-day and 30-day features per employee from current and past rows only.
3. Write the feature table to MinIO, without the training label.
4. Apply the Feast definitions and materialize the latest values into Redis.
5. Verify the point-in-time historical join and the Redis online lookup.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from feast import FeatureStore
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from feature_repo.features import OFFLINE_FEATURES_URI, employee, employee_churn_features
from src.common.spark_session import get_spark_session

FEATURE_VIEW = "employee_churn_features"
ROLLING_FEATURES = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]
KEYS = ["emp_id", "event_timestamp"]
VERIFY_ROWS = 500
VERIFY_EMPLOYEE = "EMP_0001"


def compute_features(df: DataFrame) -> DataFrame:
    """Add rolling features that use only the current row and earlier rows."""
    by_employee = Window.partitionBy("emp_id").orderBy("event_timestamp")
    last_7_days = by_employee.rowsBetween(-6, 0)
    last_30_days = by_employee.rowsBetween(-29, 0)
    is_overtime = (F.col("daily_hours") > 9.0).cast("int")
    return (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(last_7_days))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(last_30_days))
        .withColumn("overtime_days_7d", F.sum(is_overtime).over(last_7_days))
        .withColumn("weekend_work_days_30d", F.sum("is_weekend_work").over(last_30_days))
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(last_30_days))
        .withColumn("created_timestamp", F.current_timestamp())
        .drop("churned_within_30d")
    )


def verify_feature_store(store: FeatureStore, input_path: Path) -> None:
    """Fail if the historical join or the online lookup returns incomplete features."""
    feature_refs = [f"{FEATURE_VIEW}:{name}" for name in ROLLING_FEATURES]
    entities = pd.read_parquet(input_path, columns=KEYS)
    sample = entities.sample(min(VERIFY_ROWS, len(entities)), random_state=42)

    historical = store.get_historical_features(entity_df=sample, features=feature_refs).to_df()
    nulls = int(historical[ROLLING_FEATURES].isna().sum().sum())
    if len(historical) != len(sample) or nulls:
        raise ValueError(
            f"Historical join returned {len(historical)} of {len(sample)} rows and {nulls} nulls."
        )
    print(f"Historical join: {len(historical)} rows, {nulls} nulls")

    online = store.get_online_features(
        features=feature_refs, entity_rows=[{"emp_id": VERIFY_EMPLOYEE}]
    ).to_dict()
    missing = [name for name in ROLLING_FEATURES if online[name][0] is None]
    if missing:
        raise ValueError(f"Redis has no values for {VERIFY_EMPLOYEE}: {missing}")
    print(f"Redis online features for {VERIFY_EMPLOYEE}:")
    for name in ROLLING_FEATURES:
        print(f"  {name} = {online[name][0]}")


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    spark = get_spark_session(
        "build-features",
        extra_conf={"spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"},
    )
    features = compute_features(spark.read.parquet(str(input_path)))
    features.write.mode("overwrite").parquet(output_uri.replace("s3://", "s3a://", 1))
    spark.stop()

    if skip_materialize:
        return

    store = FeatureStore(repo_path=str(feast_repo))
    store.apply([employee, employee_churn_features])
    store.materialize(
        start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
        end_date=datetime(2026, 7, 1, tzinfo=timezone.utc),
    )
    verify_feature_store(store, input_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
    )
