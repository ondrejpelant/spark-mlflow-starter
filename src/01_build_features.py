"""Milestone 1: PySpark feature engineering & Feast offline/online materialization."""

from __future__ import annotations

import argparse
import os
from datetime import timedelta
from pathlib import Path

import pandas as pd
from feast import FeatureStore
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from feature_repo.features import (
    OFFLINE_FEATURES_URI,
    S3_ENDPOINT_URL,
    employee,
    employee_churn_features,
)
from src.common.spark_session import get_spark_session

FEATURE_VIEW_NAME = "employee_churn_features"
LEAKAGE_OK_MSG = "Leakage check OK (first row per emp_id: avg_daily_hours_7d == daily_hours)"
ROLLING_FEATURES = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]


def log(message: str) -> None:
    """Print s flush, aby výstup nezmizel při `docker exec -T`."""
    print(message, flush=True)


def compute_features(df: DataFrame) -> DataFrame:
    """Leak-free rolling features: okno končí na aktuálním řádku (0), nikdy nekouká dopředu."""
    base = Window.partitionBy("emp_id").orderBy("event_timestamp")
    w7 = base.rowsBetween(-6, 0)
    w30 = base.rowsBetween(-29, 0)

    return (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(w7))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(w30))
        .withColumn(
            "overtime_days_7d",
            F.sum(F.when(F.col("daily_hours") > 9.0, 1).otherwise(0)).over(w7).cast("long"),
        )
        .withColumn(
            "weekend_work_days_30d",
            F.sum(F.col("is_weekend_work")).over(w30).cast("long"),
        )
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(w30))
        .withColumn("created_timestamp", F.current_timestamp())
        # Label do feature store nepatří (leakage) – v Milestone 2 se bere přímo z T0.
        .drop("churned_within_30d")
    )


def to_utc_pandas(features: DataFrame) -> pd.DataFrame:
    """Převede Spark DF na pandas s tz-aware UTC časy (Feast to vyžaduje)."""
    pdf = features.toPandas()
    for col in ["event_timestamp", "created_timestamp"]:
        pdf[col] = pd.to_datetime(pdf[col])
        if pdf[col].dt.tz is None:
            pdf[col] = pdf[col].dt.tz_localize("UTC")
        else:
            pdf[col] = pdf[col].dt.tz_convert("UTC")
    return pdf


def write_offline(pdf: pd.DataFrame, output_uri: str) -> None:
    """Zapíše jeden parquet soubor do MinIO (Feast FileSource čte právě tento soubor)."""
    storage_options = {
        "key": os.getenv("AWS_ACCESS_KEY_ID", "minioadmin"),
        "secret": os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin"),
        "client_kwargs": {"endpoint_url": S3_ENDPOINT_URL},
    }
    pdf.to_parquet(output_uri, index=False, storage_options=storage_options)
    log(f"[M1] Offline features written: {output_uri} ({len(pdf):,} rows)")


def check_no_leakage(pdf: pd.DataFrame) -> None:
    """První řádek každého zaměstnance nemá historii => 7d průměr == daily_hours."""
    first = pdf.sort_values(["emp_id", "event_timestamp"]).groupby("emp_id").head(1)
    max_diff = (first["avg_daily_hours_7d"] - first["daily_hours"]).abs().max()
    assert max_diff < 1e-9, f"Leakage suspected: first-row diff {max_diff}"
    log(f"[M1] {LEAKAGE_OK_MSG}")


def materialize(store: FeatureStore, pdf: pd.DataFrame) -> None:
    """Zaregistruje definice a nahraje nejnovější hodnoty do Redisu."""
    store.apply([employee, employee_churn_features])
    start = pdf["event_timestamp"].min().to_pydatetime()
    end = pdf["event_timestamp"].max().to_pydatetime() + timedelta(seconds=1)
    store.materialize(start_date=start, end_date=end)
    log(f"[M1] Materialized into Redis: {start} -> {end}")


def verify(store: FeatureStore, pdf: pd.DataFrame) -> None:
    """Point-in-time historical join + online lookup z Redisu."""
    feature_refs = [f"{FEATURE_VIEW_NAME}:{name}" for name in ROLLING_FEATURES]

    # File offline store joinuje po emp_id a pak filtruje čas => na celém T0 by to
    # explodovalo (~37M řádků). Ověření na vzorku zaměstnanců stačí a počet řádků se zachová.
    sample_emps = pdf["emp_id"].drop_duplicates().sample(n=50, random_state=42)
    entity_df = pdf.loc[pdf["emp_id"].isin(sample_emps), ["emp_id", "event_timestamp"]].copy()
    hist = store.get_historical_features(entity_df=entity_df, features=feature_refs).to_df()
    assert len(hist) == len(entity_df), f"Row count mismatch: {len(hist)} vs {len(entity_df)}"
    null_share = hist[ROLLING_FEATURES].isna().mean().max()
    log(
        f"[M1] Historical features: {len(hist):,} rows "
        f"(sample of 50 employees), max null share {null_share:.4f}"
    )

    online = store.get_online_features(
        features=feature_refs,
        entity_rows=[{"emp_id": "EMP_0001"}],
    ).to_dict()
    log(f"[M1] Online features for EMP_0001: {online}")


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    spark = get_spark_session(
        "m1-build-features",
        extra_conf={"spark.sql.execution.arrow.pyspark.enabled": "true"},
    )
    try:
        raw = spark.read.parquet(str(input_path))
        log(f"[M1] Input {input_path}: {raw.count():,} rows")
        pdf = to_utc_pandas(compute_features(raw))
    finally:
        spark.stop()

    check_no_leakage(pdf)
    write_offline(pdf, output_uri)

    if skip_materialize:
        log("[M1] --skip-materialize set, skipping Feast apply/materialize.")
        return

    store = FeatureStore(repo_path=str(feast_repo))
    materialize(store, pdf)
    verify(store, pdf)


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
