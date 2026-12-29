"""Unit tests for the churn pipeline (Milestones 1-4). They need no running services."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from sklearn.linear_model import LogisticRegression

from src.common.spark_session import get_spark_session

# Module names start with a digit, so they cannot be imported with a normal import.
build = importlib.import_module("src.01_build_features")
training = importlib.import_module("src.02_train_model")
inference = importlib.import_module("src.03_batch_inference")
monitoring = importlib.import_module("src.04_drift_monitoring")

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_batch(days: int = 40, employees: int = 3) -> pd.DataFrame:
    """Create daily rows with all raw columns used by the pipeline."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=days, freq="D", tz="UTC")
    index = pd.MultiIndex.from_product(
        [[f"EMP_{i:04d}" for i in range(1, employees + 1)], dates],
        names=["emp_id", "event_timestamp"],
    )
    data = index.to_frame(index=False)
    data["daily_hours"] = rng.uniform(0, 12, len(data)).round(2)
    data["is_weekend_work"] = rng.integers(0, 2, len(data))
    for column in ["billable_ratio", "compa_ratio", "tenure_years", "months_since_promotion"]:
        data[column] = rng.uniform(0, 1, len(data))
    data["distance_km"] = rng.uniform(1, 50, len(data))
    data["enps_score"] = rng.integers(0, 11, len(data)).astype("float64")
    for column in ["work_life_balance", "compensation_fairness", "manager_support"]:
        data[column] = rng.integers(1, 6, len(data)).astype("float64")
    data["career_growth"] = rng.integers(1, 6, len(data)).astype("float64")
    data["department"] = "Data"
    data["seniority_level"] = "Mid"
    data["work_mode"] = "Remote"
    return data


# Milestone 1: features


def test_rolling_windows_use_only_past_rows() -> None:
    batch = make_batch(days=40, employees=1)
    batch["daily_hours"] = np.arange(40, dtype="float64")
    result = inference.add_rolling_features(batch)

    assert result["avg_daily_hours_7d"].iloc[0] == 0.0
    assert result["avg_daily_hours_7d"].iloc[10] == pytest.approx(np.mean(range(4, 11)))
    assert result["avg_daily_hours_30d"].iloc[35] == pytest.approx(np.mean(range(6, 36)))
    assert result["overtime_days_7d"].iloc[9] == 0  # exactly 9 hours is not overtime
    assert result["overtime_days_7d"].iloc[10] == 1

    changed = batch.copy()
    changed.loc[20:, "daily_hours"] = 999.0
    pd.testing.assert_frame_equal(
        result.iloc[:20], inference.add_rolling_features(changed).iloc[:20]
    )


def test_spark_and_inference_features_match(tmp_path: Path) -> None:
    batch = make_batch()
    batch["churned_within_30d"] = 0
    source = tmp_path / "batch.parquet"
    batch.to_parquet(source, index=False, coerce_timestamps="us")

    spark = get_spark_session("test-features", master="local[1]", shuffle_partitions=1)
    try:
        features = build.compute_features(spark.read.parquet(str(source)))
        assert "churned_within_30d" not in features.columns
        rows = features.orderBy(*build.KEYS).select(*build.ROLLING_FEATURES).collect()
    finally:
        spark.stop()

    expected = inference.add_rolling_features(batch)[build.ROLLING_FEATURES]
    np.testing.assert_allclose(np.array(rows, dtype="float64"), expected.to_numpy("float64"))


# Milestone 2: training and promotion


def test_business_profit() -> None:
    y_true = np.array([1, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 1, 1, 0])
    assert training.business_profit(y_true, y_pred) == 13_000 - 2 * 2_000


def test_pipeline_scores_missing_values() -> None:
    data = inference.add_rolling_features(make_batch())
    target = (data["daily_hours"] > 6).astype(int)
    model = training.build_pipeline(LogisticRegression()).fit(data[training.FEATURES], target)

    data.loc[::5, "enps_score"] = np.nan
    assert np.isfinite(model.predict_proba(data[training.FEATURES])).all()


def test_threshold_is_chosen_without_validation_data(monkeypatch: pytest.MonkeyPatch) -> None:
    train = inference.add_rolling_features(make_batch(days=60))
    train[training.TARGET] = (train["daily_hours"] > 6).astype(int)
    cutoff = train["event_timestamp"].max() + pd.Timedelta(days=1)
    fitted_until = []

    class Model:
        def fit(self, x, y):
            fitted_until.append(train.loc[x.index, "event_timestamp"].max())
            return self

        def predict_proba(self, x):
            proba = np.where(x["daily_hours"] > 6, 0.8, 0.3)
            return np.column_stack([1 - proba, proba])

    monkeypatch.setattr(training, "build_pipeline", lambda classifier: Model())
    threshold = training.choose_threshold(None, train, cutoff)

    assert 0.3 < threshold <= 0.8
    assert fitted_until[0] < cutoff - pd.Timedelta(days=training.TUNE_DAYS)


@pytest.mark.parametrize(
    ("current_profit", "promoted"), [(None, True), (90.0, True), (100.0, False), (110.0, False)]
)
def test_champion_gate(monkeypatch: pytest.MonkeyPatch, current_profit, promoted: bool) -> None:
    aliases = []

    class Client:
        def set_registered_model_alias(self, name, alias, version):
            aliases.append((name, alias, version))

        def set_tag(self, run_id, key, value):
            assert (run_id, key, value) == ("run-1", "promoted", str(promoted).lower())

    monkeypatch.setattr(training, "champion_profit", lambda *args: current_profit)
    monkeypatch.setattr(training, "MlflowClient", Client)
    monkeypatch.setattr(
        training.mlflow, "register_model", lambda uri, name: SimpleNamespace(version="2")
    )
    challenger = {
        "name": "candidate",
        "run_id": "run-1",
        "model_uri": "models:/m-1",
        "business_profit_eur": 100.0,
    }

    assert training.promote_if_better(challenger, "churn", "champion", None) is promoted
    assert aliases == ([("churn", "champion", "2")] if promoted else [])


def test_registry_outage_is_not_treated_as_missing_champion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Client:
        def get_model_version_by_alias(self, name, alias):
            raise MlflowException("registry is down")

    monkeypatch.setattr(training, "MlflowClient", Client)
    with pytest.raises(MlflowException, match="registry is down"):
        training.champion_profit("churn", "champion", None)


# Milestone 3: batch inference


def test_inference_does_not_import_training_code() -> None:
    source = (REPO_ROOT / "src" / "03_batch_inference.py").read_text("utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    assert "importlib" not in imported
    assert not {name for name in imported if name.startswith(("sklearn", "lightgbm"))}
    assert {name for name in imported if name.startswith("src")} == {"src.common.config"}


def test_inference_writes_complete_predictions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Model:
        def predict(self, x):
            return np.ones(len(x))

        def predict_proba(self, x):
            assert list(x.columns) == ["daily_hours", "avg_daily_hours_7d"]
            return np.tile([0.25, 0.75], (len(x), 1))

    batch = make_batch()
    batch.loc[::5, "enps_score"] = np.nan
    source, output = tmp_path / "batch.parquet", tmp_path / "scored.parquet"
    batch.to_parquet(source, index=False)
    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda uri: Model())
    monkeypatch.setattr(
        inference, "get_expected_features", lambda uri: ["daily_hours", "avg_daily_hours_7d"]
    )
    monkeypatch.setattr(inference, "get_model_version", lambda uri: "1")

    inference.run(source, output, "T2_drift", "models:/churn@champion")

    scored = pd.read_parquet(output)
    assert len(scored) == len(batch)
    assert set(monitoring.MONITORED_COLUMNS) <= set(scored.columns)
    assert scored["prediction"].eq(1).all()
    assert scored["prediction_proba"].eq(0.75).all()
    assert scored["enps_score"].isna().sum() == batch["enps_score"].isna().sum()


# Milestone 4: monitoring


def test_drift_is_detected_only_for_shifted_batch(tmp_path: Path) -> None:
    reference = make_batch(days=200, employees=5)
    reference["prediction_proba"] = reference["daily_hours"] / 20
    shifted = reference.copy()
    shifted["daily_hours"] *= 1.4
    shifted["prediction_proba"] = shifted["daily_hours"] / 20
    shifted.loc[: len(shifted) * 15 // 100 - 1, "enps_score"] = np.nan

    healthy = monitoring.evaluate_drift(reference, reference.copy(), None)
    report = tmp_path / "drift.html"
    drifted = monitoring.evaluate_drift(reference, shifted, report)

    assert not healthy["drift_detected"]
    assert healthy["missing_ratio"]["enps_score"] == 0.0
    assert drifted["drift_detected"]
    assert drifted["feature_psi"]["daily_hours"] > 0.2
    assert drifted["missing_ratio"]["enps_score"] == pytest.approx(0.15)
    assert report.is_file()


def test_push_metrics_uses_batch_as_grouping_key(monkeypatch: pytest.MonkeyPatch) -> None:
    pushed = {}
    monkeypatch.setattr(
        monitoring, "push_to_gateway", lambda url, **kwargs: pushed.update(url=url, **kwargs)
    )
    results = {
        "drift_detected": True,
        "drift_share": 0.333,
        "prediction_psi": 0.184,
        "mean_predicted_prob": 0.405,
        "feature_psi": {"daily_hours": 4.41},
        "missing_ratio": {"enps_score": 0.15},
    }

    monitoring.push_metrics(results, "T2_drift", "http://gateway")

    registry = pushed["registry"]
    assert pushed["job"] == "corptech_churn_drift"
    assert pushed["grouping_key"] == {"batch": "T2_drift"}
    assert registry.get_sample_value("mlops_dataset_drift_detected") == 1.0
    assert registry.get_sample_value("mlops_data_drift_psi", {"feature": "daily_hours"}) == 4.41
    assert registry.get_sample_value("mlops_missing_value_ratio", {"feature": "enps_score"}) == 0.15
