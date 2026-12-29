"""Milestone 4: Evidently drift detection -> Prometheus Pushgateway & Postgres/Grafana.

Steps:
1. Score the T0 reference with the same model version as the current batch.
2. Compare 11 input features and `prediction_proba` using Evidently PSI.
3. Save an interactive HTML report.
4. Push the metrics used by the Grafana dashboard and alerts to Pushgateway.
5. Add one audit row to the Postgres table `drift_runs`.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import mlflow
import pandas as pd
import psycopg2
from evidently import Report
from evidently.metrics import MissingValueCount
from evidently.presets import DataDriftPreset
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)

PREDICTION = "prediction_proba"
MONITORED_FEATURES = [
    "daily_hours",
    "enps_score",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "billable_ratio",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]
MONITORED_COLUMNS = [*MONITORED_FEATURES, PREDICTION]

DRIFT_SHARE_THRESHOLD = 0.3  # Alert when at least 30% of monitored columns have drifted.
PREDICTION_PSI_THRESHOLD = 0.2  # Alert when the predictions themselves shift strongly.


def get_model_info(current: pd.DataFrame) -> tuple[str, str]:
    """Return the name and version of the model that scored the current batch."""
    reference = current["model_uri"].iloc[0].removeprefix("models:/")
    name = reference.split("@")[0].split("/")[0]
    return name, str(current["model_version"].iloc[0])


def score_reference(reference: pd.DataFrame, name: str, version: str) -> pd.DataFrame:
    """Score the reference data with the same model version as the current batch."""
    if PREDICTION in reference.columns:
        return reference

    # The module name starts with a digit, so it cannot be imported with a normal import.
    inference = importlib.import_module("src.03_batch_inference")
    model_uri = f"models:/{name}/{version}"
    scored = inference.add_rolling_features(reference)
    model = mlflow.sklearn.load_model(model_uri)
    features = inference.get_expected_features(model_uri)
    scored[PREDICTION] = model.predict_proba(scored[features])[:, 1]
    return scored


def evaluate_drift(
    reference: pd.DataFrame, current: pd.DataFrame, html_report_path: Path | None
) -> dict:
    """Compare both datasets with Evidently and return the key metrics."""
    report = Report(
        [
            DataDriftPreset(
                columns=MONITORED_COLUMNS, method="psi", drift_share=DRIFT_SHARE_THRESHOLD
            ),
            MissingValueCount(column="enps_score"),
        ],
        include_tests=True,
    )
    snapshot = report.run(
        reference_data=reference[MONITORED_COLUMNS], current_data=current[MONITORED_COLUMNS]
    )
    if html_report_path is not None:
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_report_path))

    psi = {}
    drift_share = None
    for metric in snapshot.dict()["metrics"]:
        metric_type = metric["config"]["type"]
        if metric_type.endswith(":ValueDrift"):
            psi[metric["config"]["column"]] = float(metric["value"])
        elif metric_type.endswith(":DriftedColumnsCount"):
            drift_share = float(metric["value"]["share"])
    if drift_share is None or set(psi) != set(MONITORED_COLUMNS):
        raise ValueError("Evidently did not return all expected drift metrics.")

    prediction_psi = psi.pop(PREDICTION)
    return {
        "feature_psi": psi,
        "drift_share": drift_share,
        "prediction_psi": prediction_psi,
        "drift_detected": (
            drift_share >= DRIFT_SHARE_THRESHOLD or prediction_psi >= PREDICTION_PSI_THRESHOLD
        ),
        "missing_ratio": {name: float(current[name].isna().mean()) for name in MONITORED_FEATURES},
        "daily_hours_mean": float(current["daily_hours"].mean()),
        "mean_predicted_prob": float(current[PREDICTION].mean()),
    }


def push_metrics(results: dict, batch_name: str, gateway_url: str) -> None:
    """Send the current values to Prometheus Pushgateway."""
    registry = CollectorRegistry()

    def set_gauge(name: str, description: str, value: float) -> None:
        Gauge(name, description, registry=registry).set(value)

    set_gauge(
        METRIC_DATASET_DRIFT_DETECTED, "1 if drift was detected", float(results["drift_detected"])
    )
    set_gauge(METRIC_DATASET_DRIFT_SHARE, "Share of drifted columns", results["drift_share"])
    set_gauge(METRIC_PREDICTION_DRIFT_SCORE, "Prediction PSI", results["prediction_psi"])
    set_gauge(METRIC_MEAN_PREDICTED_PROB, "Mean churn probability", results["mean_predicted_prob"])

    psi_gauge = Gauge(METRIC_DATA_DRIFT_PSI, "Feature PSI", ["feature"], registry=registry)
    for feature, value in results["feature_psi"].items():
        psi_gauge.labels(feature=feature).set(value)
    missing_gauge = Gauge(
        METRIC_MISSING_VALUE_RATIO, "Missing value ratio", ["feature"], registry=registry
    )
    for feature, value in results["missing_ratio"].items():
        missing_gauge.labels(feature=feature).set(value)

    push_to_gateway(
        gateway_url,
        job=PUSHGATEWAY_JOB_NAME,
        grouping_key={"batch": batch_name},
        registry=registry,
    )


def save_run(
    results: dict,
    batch_name: str,
    model: tuple[str, str],
    report_path: Path | None,
    dsn: str,
) -> None:
    """Add one row with the results to the Postgres audit history."""
    row = {
        "batch_name": batch_name,
        "model_name": model[0],
        "model_version": model[1],
        "dataset_drift_detected": results["drift_detected"],
        "drifted_features_share": results["drift_share"],
        "max_feature_psi": max(results["feature_psi"].values()),
        "prediction_drift_score": results["prediction_psi"],
        "enps_missing_ratio": results["missing_ratio"]["enps_score"],
        "daily_hours_mean": results["daily_hours_mean"],
        "mean_predicted_prob": results["mean_predicted_prob"],
        "report_path": str(report_path) if report_path else None,
    }
    query = """
        INSERT INTO drift_runs (
            batch_name, model_name, model_version, dataset_drift_detected,
            drifted_features_share, max_feature_psi, prediction_drift_score,
            enps_missing_ratio, daily_hours_mean, mean_predicted_prob, report_path
        ) VALUES (
            %(batch_name)s, %(model_name)s, %(model_version)s, %(dataset_drift_detected)s,
            %(drifted_features_share)s, %(max_feature_psi)s, %(prediction_drift_score)s,
            %(enps_missing_ratio)s, %(daily_hours_mean)s, %(mean_predicted_prob)s,
            %(report_path)s
        )
    """
    connection = psycopg2.connect(dsn)
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute(query, row)
    finally:
        connection.close()


def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
) -> None:
    """Compute data/prediction drift with Evidently and publish to Prometheus + Postgres."""
    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    current = pd.read_parquet(current_path)
    model = get_model_info(current)
    reference = score_reference(pd.read_parquet(reference_path), *model)

    results = evaluate_drift(reference, current, html_report_path)
    push_metrics(results, batch_name, settings.pushgateway_url)
    save_run(results, batch_name, model, html_report_path, settings.monitoring_postgres_dsn)

    status = "DRIFT DETECTED" if results["drift_detected"] else "STABLE"
    print(f"Batch {batch_name}: {status}")
    print(f"Drifted columns: {results['drift_share']:.1%}")
    print(f"Prediction PSI: {results['prediction_psi']:.3f}")
    print(f"Missing enps_score: {results['missing_ratio']['enps_score']:.1%}")
    print("Features with the highest PSI:")
    for feature, value in sorted(results["feature_psi"].items(), key=lambda item: -item[1])[:4]:
        print(f"  {feature}: {value:.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate data & prediction drift with Evidently AI."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference dataset Parquet (e.g. data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Current scored production batch Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Batch label shown in Grafana and Postgres (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional HTML report path (e.g. reports/drift_T1_normal.html).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        reference_path=args.reference,
        current_path=args.current,
        batch_name=args.batch_name,
        html_report_path=args.html_report,
    )
