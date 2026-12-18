"""Milestone 3: Decoupled batch inference using MLflow Registry (@champion).

TODO (Student Deliverable):
1. Remain completely decoupled from `02_train_model.py` (no hardcoded model file paths or
   training hyperparameters — load purely from MLflow Model Registry via `--model-uri`).
2. Read the production batch (`--input`, e.g., `raw_T1_prod_normal.parquet` or
   `raw_T2_prod_drift.parquet`) and compute/enrich the exact inference feature columns
   expected by the registered model signature.
3. Load the `@champion` model (`mlflow.pyfunc.load_model` or `mlflow.sklearn.load_model` /
   `mlflow.lightgbm.load_model`) using `--model-uri`.
4. Generate `prediction` (`int`, 0/1) and `prediction_proba` (`float`, churn probability)
   plus `batch_name` and `model_uri` metadata columns.
5. Save the scored DataFrame (preserving monitored input features such as `daily_hours`,
   `enps_score`, `compa_ratio`, `work_life_balance`, etc.) to `--output` Parquet for
   Milestone 4 drift monitoring.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import get_model_info

from src.common.config import Settings

KEYS = ["emp_id", "event_timestamp"]
OVERTIME_HOURS = 9.0


def add_rolling_features(batch: pd.DataFrame) -> pd.DataFrame:
    """Compute the same backward-looking 7-day and 30-day features as Milestone 1."""
    data = batch.sort_values(KEYS, ignore_index=True)
    data["is_overtime"] = (data["daily_hours"] > OVERTIME_HOURS).astype("int64")

    def rolling(column: str, days: int, function: str) -> pd.Series:
        windows = data.groupby("emp_id")[column].rolling(days, min_periods=1)
        return windows.agg(function).reset_index(level=0, drop=True)

    data["avg_daily_hours_7d"] = rolling("daily_hours", 7, "mean")
    data["avg_daily_hours_30d"] = rolling("daily_hours", 30, "mean")
    data["overtime_days_7d"] = rolling("is_overtime", 7, "sum")
    data["weekend_work_days_30d"] = rolling("is_weekend_work", 30, "sum")
    data["avg_billable_ratio_30d"] = rolling("billable_ratio", 30, "mean")
    return data.drop(columns="is_overtime")


def get_expected_features(model_uri: str) -> list[str]:
    """Read the required input columns from the registered model signature."""
    signature = get_model_info(model_uri).signature
    if signature is None:
        raise ValueError(f"Model {model_uri} has no signature.")
    return signature.inputs.input_names()


def get_model_version(model_uri: str) -> str:
    """Return the version behind a models:/name@alias or models:/name/version URI."""
    reference = model_uri.removeprefix("models:/")
    if "@" in reference:
        name, alias = reference.split("@", maxsplit=1)
        return str(MlflowClient().get_model_version_by_alias(name, alias).version)
    return reference.rsplit("/", maxsplit=1)[-1]


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
) -> None:
    """Score a production batch using the @champion model from MLflow Registry."""
    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    model = mlflow.sklearn.load_model(model_uri)
    expected_features = get_expected_features(model_uri)

    batch = pd.read_parquet(input_path)
    scored = add_rolling_features(batch)
    missing = sorted(set(expected_features) - set(scored.columns))
    if missing:
        raise ValueError(f"Batch {batch_name} is missing model features: {missing}")

    model_input = scored[expected_features]
    scored["prediction"] = model.predict(model_input).astype("int32")
    scored["prediction_proba"] = model.predict_proba(model_input)[:, 1].astype("float64")
    scored["batch_name"] = batch_name
    scored["model_uri"] = model_uri
    model_version = get_model_version(model_uri)
    scored["model_version"] = model_version

    if len(scored) != len(batch):
        raise ValueError(f"Scored {len(scored)} rows, expected {len(batch)}.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(output_path, index=False)

    flagged = scored[scored["prediction"] == 1]
    print(f"Batch {batch_name}: {len(scored)} rows, model version {model_version}")
    print(f"Flagged: {len(flagged)} rows, {flagged['emp_id'].nunique()} employees")
    print(f"Mean churn probability: {scored['prediction_proba'].mean():.3f}")
    print(f"Missing enps_score: {scored['enps_score'].isna().mean():.1%}")
    print(f"Saved to {output_path}")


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
