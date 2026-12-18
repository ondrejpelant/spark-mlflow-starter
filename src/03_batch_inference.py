"""Milestone 3: Decoupled batch inference using MLflow Registry (@champion).

This script knows nothing about training code, hyperparameters or artifact paths:
- the model is loaded only by its Registry URI (default `models:/corptech_employee_churn@champion`),
- the input columns and their types come from the registered model signature,
- the decision threshold comes from the model's own metadata.
It only shares the rolling-feature definition (`src/common/features.py`) with Milestone 1,
so production features are computed exactly like the training features.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")  # no git binary in the container

import mlflow  # noqa: E402
import pandas as pd
from mlflow.models import get_model_info

from src.common.config import Settings
from src.common.features import (
    ENTITY_KEY,
    TIMESTAMP_COL,
    add_rolling_features,
)
from src.common.spark_session import get_spark_session

DEFAULT_THRESHOLD = 0.5


def compute_batch_features(input_path: Path) -> pd.DataFrame:
    """Same leak-free rolling windows as Milestone 1, computed on the incoming batch."""
    spark = get_spark_session("batch-inference")
    sdf = add_rolling_features(spark.read.parquet(str(input_path)))
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = str(Path(tmp_dir) / "batch_features")
        sdf.write.mode("overwrite").parquet(tmp_path)
        spark.stop()
        pdf = pd.read_parquet(tmp_path)
    pdf[TIMESTAMP_COL] = pd.to_datetime(pdf[TIMESTAMP_COL], utc=True)
    return pdf.sort_values([ENTITY_KEY, TIMESTAMP_COL]).reset_index(drop=True)


def align_to_signature(df: pd.DataFrame, model_uri: str) -> tuple[pd.DataFrame, dict]:
    """Select and cast the columns the registered model expects (from its signature)."""
    info = get_model_info(model_uri)
    if info.signature is None:
        raise ValueError(f"Model {model_uri} has no signature - cannot align features.")
    expected = info.signature.inputs.input_types_dict()
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Batch is missing model input columns: {missing}")
    x = df[list(expected)].copy()
    for col, dtype in expected.items():
        x[col] = x[col].astype("object" if getattr(dtype, "name", "") == "string" else "float64")
    return x, (info.metadata or {})


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
) -> None:
    """Score a production batch using the @champion model from MLflow Registry."""
    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    batch = compute_batch_features(input_path)
    print(f"[{batch_name}] {len(batch):,} rows, {batch[ENTITY_KEY].nunique():,} employees")

    x, metadata = align_to_signature(batch, model_uri)
    threshold = float(metadata.get("decision_threshold", DEFAULT_THRESHOLD))
    model = mlflow.sklearn.load_model(model_uri)
    n_null = int(x.isna().sum().sum())
    print(f"Loaded {model_uri} (threshold {threshold:.2f}); NULL input values: {n_null:,}")

    proba = model.predict_proba(x)[:, 1]
    scored = batch.drop(columns=["created_timestamp"], errors="ignore").copy()
    scored["prediction_proba"] = proba.astype("float64")
    scored["prediction"] = (proba >= threshold).astype("int64")
    scored["batch_name"] = batch_name
    scored["model_uri"] = model_uri

    assert scored["prediction_proba"].between(0, 1).all(), "probabilities outside [0, 1]"
    assert scored["prediction_proba"].notna().all(), "NaN probabilities"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(output_path, index=False)
    print(
        f"Wrote {output_path}: {len(scored):,} rows | flagged {int(scored['prediction'].sum()):,} "
        f"({scored['prediction'].mean():.2%}) | mean proba {scored['prediction_proba'].mean():.4f}"
    )


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"
    parser = argparse.ArgumentParser(description="Run batch inference via MLflow @champion.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input production batch Parquet (e.g. data/raw_T1_prod_normal.parquet).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output predictions Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Logical batch identifier (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--model-uri",
        default=default_uri,
        help=f"MLflow Model Registry URI (default: {default_uri}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
    )
