"""Milestone 1: PySpark feature engineering & Feast offline/online materialization.

TODO (Student Deliverable):
1. Initialize a SparkSession via `src.common.spark_session.get_spark_session`.
2. Read the input Parquet dataset (default: `data/raw_T0_train.parquet`).
3. Compute rolling 7-day and 30-day behavioral features per `emp_id` ordered by
   `event_timestamp` using PySpark `Window` functions (no future leakage!):
   - `avg_daily_hours_7d`, `avg_daily_hours_30d`
   - `overtime_days_7d` (days with `daily_hours > 9.0`)
   - `weekend_work_days_30d`
   - `avg_billable_ratio_30d`
   - `created_timestamp` (`current_timestamp()`)
4. Write the resulting feature table as Parquet to MinIO (`s3a://feast-offline/...`
   or via pyarrow/s3fs to `s3://feast-offline/...`) ensuring UTC timestamps.
5. Unless `--skip-materialize` is set:
   - Run `FeatureStore(repo_path=feast_repo).apply(...)` (or `feast apply`).
   - Materialize features into Redis online store (`store.materialize(...)`).
   - Verify a sample `store.get_historical_features(...)` call succeeds without leakage.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from feast import FeatureStore
from pyspark.sql import Window
from pyspark.sql import functions as F

from feature_repo.features import OFFLINE_FEATURES_URI, employee, employee_churn_features
from src.common.spark_session import get_spark_session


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
    df = spark.read.parquet(str(input_path))
    by_employee = Window.partitionBy("emp_id").orderBy("event_timestamp")
    last_7_days = by_employee.rowsBetween(-6, 0)
    last_30_days = by_employee.rowsBetween(-29, 0)
    is_overtime = (F.col("daily_hours") > 9.0).cast("int")
    features = (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(last_7_days))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(last_30_days))
        .withColumn("overtime_days_7d", F.sum(is_overtime).over(last_7_days))
        .withColumn("weekend_work_days_30d", F.sum("is_weekend_work").over(last_30_days))
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(last_30_days))
        .withColumn("created_timestamp", F.current_timestamp())
        .drop("churned_within_30d")
    )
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

    sample = pd.read_parquet(input_path, columns=["emp_id", "event_timestamp"]).sample(
        5, random_state=42
    )
    result = store.get_historical_features(
        entity_df=sample,
        features=[
            "employee_churn_features:avg_daily_hours_7d",
            "employee_churn_features:overtime_days_7d",
        ],
    ).to_df()
    print(result)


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
