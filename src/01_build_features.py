"""Milestone 1: PySpark feature engineering & Feast offline/online materialization.

Steps:
1. Initialize a SparkSession via `src.common.spark_session.get_spark_session`.
2. Read the input Parquet dataset (default: `data/raw_T0_train.parquet`).
3. Compute leak-free rolling 7-day and 30-day behavioral features per `emp_id` ordered by
   `event_timestamp` with PySpark `Window` functions (current row + previous rows only):
   `avg_daily_hours_7d`, `avg_daily_hours_30d`, `overtime_days_7d`,
   `weekend_work_days_30d`, `avg_billable_ratio_30d`, plus `created_timestamp`.
4. Write the feature table as Parquet to MinIO (`s3a://feast-offline/...`) with UTC timestamps.
5. Unless `--skip-materialize` is set: apply the Feast definitions, materialize into Redis
   and verify point-in-time historical retrieval and online retrieval.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from feature_repo.features import (
    FEATURE_NAMES,
    FEATURE_VIEW_NAME,
    OFFLINE_FEATURES_URI,
    ROLLING_FEATURES,
    employee,
    employee_churn_features,
)
from src.common.spark_session import get_spark_session

ENTITY_KEY = "emp_id"
TIMESTAMP_COL = "event_timestamp"
OVERTIME_THRESHOLD_HOURS = 9.0
LABEL_COL = "churned_within_30d"
VERIFY_SAMPLE_SIZE = 1_000
VERIFY_EMPLOYEE = "EMP_0001"


def build_features(raw: DataFrame) -> DataFrame:
    """Add leak-free rolling features; each row only sees itself and earlier rows."""
    ordered = Window.partitionBy(ENTITY_KEY).orderBy(TIMESTAMP_COL)
    w7 = ordered.rowsBetween(-6, Window.currentRow)
    w30 = ordered.rowsBetween(-29, Window.currentRow)

    is_overtime = (F.col("daily_hours") > OVERTIME_THRESHOLD_HOURS).cast("long")

    features = (
        raw.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(w7))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(w30))
        .withColumn("overtime_days_7d", F.sum(is_overtime).over(w7))
        .withColumn("weekend_work_days_30d", F.sum(F.col("is_weekend_work").cast("long")).over(w30))
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(w30))
        .withColumn("created_timestamp", F.current_timestamp())
    )

    # The label stays out of the feature store: it is joined from the entity dataframe
    # at training time, so it can never leak into inference features.
    return features.select(ENTITY_KEY, TIMESTAMP_COL, *FEATURE_NAMES, "created_timestamp")


def to_s3a(uri: str) -> str:
    """Spark's Hadoop connector needs the `s3a://` scheme; Feast uses `s3://`."""
    return uri.replace("s3://", "s3a://", 1)


def materialize_and_verify(feast_repo: Path, input_path: Path) -> None:
    """Apply Feast definitions, load Redis and check offline + online retrieval."""
    from feast import FeatureStore

    store = FeatureStore(repo_path=str(feast_repo))
    store.apply([employee, employee_churn_features])
    print(f"Feast apply: entity '{employee.name}', feature view '{FEATURE_VIEW_NAME}'")

    entities = pd.read_parquet(input_path, columns=[ENTITY_KEY, TIMESTAMP_COL])
    entities[TIMESTAMP_COL] = pd.to_datetime(entities[TIMESTAMP_COL], utc=True)
    start = entities[TIMESTAMP_COL].min().to_pydatetime()
    end = (entities[TIMESTAMP_COL].max() + timedelta(days=1)).to_pydatetime()

    store.materialize(start_date=start, end_date=end, feature_views=[FEATURE_VIEW_NAME])
    print(f"Materialized {FEATURE_VIEW_NAME} into Redis for {start.date()} - {end.date()}")

    feature_refs = [f"{FEATURE_VIEW_NAME}:{name}" for name in FEATURE_NAMES]

    sample = entities.sample(n=min(VERIFY_SAMPLE_SIZE, len(entities)), random_state=42).reset_index(
        drop=True
    )
    historical = store.get_historical_features(entity_df=sample, features=feature_refs).to_df()
    rolling_nulls = int(historical[list(ROLLING_FEATURES)].isna().sum().sum())
    print(
        f"get_historical_features: {len(sample)} entity rows -> {len(historical)} rows, "
        f"{rolling_nulls} null rolling values"
    )
    if len(historical) != len(sample) or rolling_nulls:
        raise RuntimeError("Point-in-time join changed the row count or returned null features.")

    online = store.get_online_features(
        features=feature_refs, entity_rows=[{ENTITY_KEY: VERIFY_EMPLOYEE}]
    ).to_dict()
    missing = [name for name in ROLLING_FEATURES if online.get(name, [None])[0] is None]
    print(f"get_online_features({VERIFY_EMPLOYEE}):")
    for name in ROLLING_FEATURES:
        print(f"  {name} = {online[name][0]}")
    if missing:
        raise RuntimeError(f"Online store returned null values for {missing}.")


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    spark = get_spark_session(
        "01_build_features",
        extra_conf={"spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"},
    )
    try:
        raw = spark.read.parquet(str(input_path))
        features = build_features(raw)

        # One file keeps the offline table easy for Feast (pyarrow/s3fs) to read.
        features.coalesce(1).write.mode("overwrite").parquet(to_s3a(output_uri))
        written = spark.read.parquet(to_s3a(output_uri))
        print(f"Wrote {written.count():,} feature rows to {output_uri}")
    finally:
        spark.stop()

    if not skip_materialize:
        materialize_and_verify(feast_repo, input_path)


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
