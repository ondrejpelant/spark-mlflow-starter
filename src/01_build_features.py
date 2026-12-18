"""Milestone 1: PySpark feature engineering & Feast offline/online materialization.

Steps:
1. Read raw T0 Parquet with PySpark.
2. Compute leak-free rolling 7d / 30d features per `emp_id` (shared logic in
   `src/common/features.py`, reused in Milestone 3).
3. Write one Parquet file with UTC timestamps to MinIO
   (`s3://feast-offline/features/employee_churn_features.parquet`).
4. `feast apply` + materialize into Redis.
5. Verify point-in-time historical retrieval (no leakage) and online retrieval.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import fs

from feature_repo.features import (
    OFFLINE_FEATURES_URI,
    S3_ENDPOINT_URL,
    employee,
    employee_churn_features,
)
from src.common.features import (
    ALL_FEATURES,
    CREATED_TIMESTAMP_COL,
    ENTITY_KEY,
    ROLLING_FEATURES,
    TIMESTAMP_COL,
    add_rolling_features,
    select_feature_columns,
)
from src.common.spark_session import get_spark_session

FEATURE_VIEW_NAME = "employee_churn_features"


def _s3_filesystem() -> fs.S3FileSystem:
    endpoint = S3_ENDPOINT_URL
    scheme = "https" if endpoint.startswith("https://") else "http"
    return fs.S3FileSystem(
        endpoint_override=endpoint.split("://", 1)[-1],
        scheme=scheme,
        access_key=os.getenv("AWS_ACCESS_KEY_ID", "minioadmin"),
        secret_key=os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin"),
        region=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
    )


def build_features(input_path: Path) -> pd.DataFrame:
    """Compute rolling features in PySpark and return them as a UTC-aware pandas frame."""
    spark = get_spark_session("build-features")
    raw = spark.read.parquet(str(input_path))
    features_sdf = select_feature_columns(add_rolling_features(raw))

    # Hand over to pandas via a temporary Parquet dir: keeps timestamps as exact UTC
    # instants (toPandas() would convert them using the machine's local timezone).
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = str(Path(tmp_dir) / "features")
        features_sdf.write.mode("overwrite").parquet(tmp_path)
        spark.stop()
        pdf = pd.read_parquet(tmp_path)

    for col in (TIMESTAMP_COL, CREATED_TIMESTAMP_COL):
        pdf[col] = pd.to_datetime(pdf[col])
        if pdf[col].dt.tz is None:
            pdf[col] = pdf[col].dt.tz_localize("UTC")
        else:
            pdf[col] = pdf[col].dt.tz_convert("UTC")

    pdf = pdf.sort_values([ENTITY_KEY, TIMESTAMP_COL]).reset_index(drop=True)
    print(
        f"Built {len(pdf):,} feature rows for {pdf[ENTITY_KEY].nunique():,} employees "
        f"({pdf[TIMESTAMP_COL].min()} -> {pdf[TIMESTAMP_COL].max()})."
    )
    return pdf


def write_offline_features(pdf: pd.DataFrame, output_uri: str) -> None:
    """Write a single Parquet file to MinIO (single file = simplest for Feast's file store)."""
    table = pa.Table.from_pandas(pdf, preserve_index=False)
    target = output_uri.removeprefix("s3://").removeprefix("s3a://")
    pq.write_table(table, target, filesystem=_s3_filesystem())
    print(f"Wrote offline features to {output_uri}")


def apply_and_materialize(feast_repo: Path, pdf: pd.DataFrame):
    from feast import FeatureStore

    store = FeatureStore(repo_path=str(feast_repo))
    store.apply([employee, employee_churn_features])
    print("Feast apply done (entity `emp_id`, feature view `employee_churn_features`).")

    start = pdf[TIMESTAMP_COL].min().to_pydatetime() - timedelta(seconds=1)
    end = pdf[TIMESTAMP_COL].max().to_pydatetime() + timedelta(seconds=1)
    store.materialize(start_date=start, end_date=end, feature_views=[FEATURE_VIEW_NAME])
    print(f"Materialized {FEATURE_VIEW_NAME} into Redis ({start} -> {end}).")
    return store


def verify_feature_store(store, pdf: pd.DataFrame, sample_size: int) -> None:
    """Point-in-time check: values fetched by Feast must equal the Spark values at that time."""
    n = len(pdf) if sample_size <= 0 else min(sample_size, len(pdf))
    spine = pdf[[ENTITY_KEY, TIMESTAMP_COL]].sample(n=n, random_state=42)
    feature_refs = [f"{FEATURE_VIEW_NAME}:{name}" for name in ALL_FEATURES]

    hist = store.get_historical_features(entity_df=spine, features=feature_refs).to_df()
    assert len(hist) == len(spine), f"Row count changed: {len(spine)} -> {len(hist)}"
    nulls = int(hist[ROLLING_FEATURES].isna().sum().sum())
    assert nulls == 0, f"{nulls} NULL rolling feature values after point-in-time join"

    # Leakage check: the joined value must be exactly the row valid at that timestamp,
    # never a later one.
    expected = pdf.set_index([ENTITY_KEY, TIMESTAMP_COL])[ROLLING_FEATURES]
    got = hist.set_index([ENTITY_KEY, TIMESTAMP_COL])[ROLLING_FEATURES]
    diff = (got - expected.loc[got.index]).abs().max().max()
    assert diff < 1e-9, f"Point-in-time mismatch (max abs diff {diff})"
    print(f"[OK] get_historical_features: {len(hist):,} rows, 0 NULLs, values match (no leakage).")

    sample_emp = "EMP_0001" if "EMP_0001" in set(pdf[ENTITY_KEY]) else pdf[ENTITY_KEY].iloc[0]
    online = store.get_online_features(
        features=feature_refs, entity_rows=[{ENTITY_KEY: sample_emp}]
    ).to_dict()
    missing = [k for k in ROLLING_FEATURES if online[k][0] is None]
    assert not missing, f"Online store returned NULL for {missing}"
    print(f"[OK] get_online_features({sample_emp}) from Redis:")
    for name in ROLLING_FEATURES:
        print(f"     {name:<24} = {online[name][0]}")


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
    verify_sample_size: int = 5000,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    pdf = build_features(input_path)
    write_offline_features(pdf, output_uri)
    if skip_materialize:
        print("--skip-materialize set: skipping Feast apply/materialize.")
        return
    store = apply_and_materialize(feast_repo, pdf)
    verify_feature_store(store, pdf, verify_sample_size)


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
    parser.add_argument(
        "--verify-sample-size",
        type=int,
        default=5000,
        help="Rows checked by get_historical_features (0 = all T0 rows, slower).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
        verify_sample_size=args.verify_sample_size,
    )
