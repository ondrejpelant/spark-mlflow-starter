"""Milestone 2: Leak-free training via Feast, MLflow tracking & @champion promotion.

TODO (Student Deliverable):
1. Load the labeled entity spine `(emp_id, event_timestamp, churned_within_30d)`
   from `--entity-input` (`data/raw_T0_train.parquet`).
2. Pull point-in-time-correct training features via `FeatureStore.get_historical_features(...)`.
3. Split strictly by time using `--cutoff-date` (e.g. train < cutoff, val >= cutoff)
   — NEVER use random `train_test_split` on temporal employee data!
4. Train candidate models explored in `notebooks/sandbox.ipynb` (e.g., Logistic Regression
   baseline vs. LightGBM classifier inside a scikit-learn preprocessing `Pipeline`).
   Note: The real 200-day Cloudflare R2 dataset has an imbalanced ~1–2% 30-day churn rate,
   so consider `class_weight="balanced"` / `scale_pos_weight` and decision-threshold tuning
   for `business_profit_eur`.
5. Evaluate on the temporal validation set:
   - `roc_auc`
   - `f1`
   - `business_profit_eur` (`TP * 13_000 - FP * 2_000`, assuming EUR 15,000 replacement cost
     saved per retained churner minus EUR 2,000 retention incentive per flagged employee).
6. Log parameters, metrics, a feature-importance Matplotlib PNG artifact, and model
   input/output signature (`mlflow.models.infer_signature`) to MLflow.
7. Compare candidate against the current `models:/<model_name>@<champion_alias>` (if one
   exists); if better (e.g., higher `business_profit_eur` or `roc_auc`), register the new
   version and move the `@champion` alias via `MlflowClient().set_registered_model_alias(...)`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from feast import FeatureStore
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.config import Settings

RETENTION_SAVINGS_EUR = 13_000.0  # 15,000 replacement cost avoided - 2,000 intervention cost
INTERVENTION_COST_EUR = 2_000.0

KEYS = ["emp_id", "event_timestamp"]
TARGET = "churned_within_30d"
FEATURE_VIEW = "employee_churn_features"
CATEGORICAL = ["department", "seniority_level", "work_mode"]
NUMERIC = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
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
FEATURES = NUMERIC + CATEGORICAL

FEAST_BATCH_ROWS = 10_000  # The Feast file join is memory-intensive, so read in batches.
TUNE_DAYS = 30  # The last days of the training period are used to choose the threshold.

# Model components that MLflow may safely load back from storage.
TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "numpy.dtype",
]


def load_training_data(entity_input: Path, feast_repo: Path) -> pd.DataFrame:
    """Join labels with point-in-time-correct features from Feast."""
    entities = pd.read_parquet(entity_input, columns=[*KEYS, TARGET])
    store = FeatureStore(repo_path=str(feast_repo))
    feature_refs = [f"{FEATURE_VIEW}:{name}" for name in FEATURES]

    batches = []
    for start in range(0, len(entities), FEAST_BATCH_ROWS):
        batch = entities.iloc[start : start + FEAST_BATCH_ROWS]
        batches.append(
            store.get_historical_features(entity_df=batch, features=feature_refs).to_df()
        )
        print(f"Feast: {min(start + FEAST_BATCH_ROWS, len(entities))}/{len(entities)} rows")

    data = pd.concat(batches, ignore_index=True)
    if len(data) != len(entities):
        raise ValueError(f"Feast returned {len(data)} rows, expected {len(entities)}.")
    data[NUMERIC] = data[NUMERIC].astype("float64")
    return data.sort_values(KEYS, ignore_index=True)


def make_candidates() -> dict:
    """Return untrained versions of the models compared in the sandbox notebook."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "lightgbm": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=7,
            min_child_samples=500,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_lambda=10,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        ),
    }


def build_pipeline(classifier) -> Pipeline:
    """Combine preprocessing and a classifier into one model."""
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    preprocess = ColumnTransformer(
        [
            ("num", numeric, NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", classifier)])


def business_profit(y_true, y_pred) -> float:
    """Return the profit in EUR from correct alerts minus the cost of false alarms."""
    true_positives = ((y_pred == 1) & (y_true == 1)).sum()
    false_positives = ((y_pred == 1) & (y_true == 0)).sum()
    return float(true_positives * RETENTION_SAVINGS_EUR - false_positives * INTERVENTION_COST_EUR)


def choose_threshold(classifier, train: pd.DataFrame, cutoff: pd.Timestamp) -> float:
    """Find the most profitable threshold on the end of the training period."""
    tune_start = cutoff - pd.Timedelta(days=TUNE_DAYS)
    fit_part = train[train["event_timestamp"] < tune_start]
    tune_part = train[train["event_timestamp"] >= tune_start]

    model = build_pipeline(classifier).fit(fit_part[FEATURES], fit_part[TARGET])
    proba = model.predict_proba(tune_part[FEATURES])[:, 1]
    thresholds = np.arange(0.01, 1.00, 0.01).round(2)
    profits = [business_profit(tune_part[TARGET], (proba >= t).astype(int)) for t in thresholds]
    return float(thresholds[int(np.argmax(profits))])


def evaluate(model, val: pd.DataFrame) -> dict[str, float]:
    """Evaluate a model on the validation period."""
    pred = model.predict(val[FEATURES])
    proba = model.predict_proba(val[FEATURES])[:, 1]
    return {
        "roc_auc": float(roc_auc_score(val[TARGET], proba)),
        "f1": float(f1_score(val[TARGET], pred)),
        "business_profit_eur": business_profit(val[TARGET], pred),
    }


def plot_importance(pipeline: Pipeline, title: str):
    """Plot the 15 features with the strongest influence on the model."""
    classifier = pipeline.named_steps["model"]
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    if hasattr(classifier, "coef_"):
        values = np.abs(classifier.coef_[0])
    else:
        values = classifier.feature_importances_
    figure, axis = plt.subplots(figsize=(8, 5))
    pd.Series(values, index=names).sort_values().tail(15).plot.barh(ax=axis)
    axis.set_title(title)
    figure.tight_layout()
    return figure


def train_candidate(
    name: str, train: pd.DataFrame, val: pd.DataFrame, cutoff: pd.Timestamp
) -> dict:
    """Train one candidate, evaluate it and log the run to MLflow."""
    threshold = choose_threshold(make_candidates()[name], train, cutoff)
    pipeline = build_pipeline(make_candidates()[name]).fit(train[FEATURES], train[TARGET])

    # Store the threshold inside the model so that predict() returns the final 0/1 decision.
    model = FixedThresholdClassifier(
        FrozenEstimator(pipeline), threshold=threshold, response_method="predict_proba"
    ).fit(train[FEATURES], train[TARGET])
    metrics = evaluate(model, val)

    with mlflow.start_run(run_name=name) as active_run:
        mlflow.log_params(pipeline.named_steps["model"].get_params())
        mlflow.log_params(
            {
                "model_family": name,
                "cutoff_date": cutoff.date().isoformat(),
                "threshold": threshold,
                "train_rows": len(train),
                "val_rows": len(val),
            }
        )
        mlflow.log_dict({"features": FEATURES}, "features.json")
        mlflow.log_metrics(metrics)

        figure = plot_importance(pipeline, f"Feature importance: {name}")
        mlflow.log_figure(figure, "feature_importance.png")
        plt.close(figure)

        sample = train[FEATURES].head(100)
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(sample, model.predict(sample)),
            skops_trusted_types=TRUSTED_TYPES,
        )

    print(f"{name}: threshold={threshold}, {metrics}")
    return {
        "name": name,
        "run_id": active_run.info.run_id,
        "model_uri": model_info.model_uri,
        **metrics,
    }


def champion_profit(model_name: str, alias: str, val: pd.DataFrame) -> float | None:
    """Evaluate the current champion on the same validation data, if one exists."""
    try:
        MlflowClient().get_model_version_by_alias(model_name, alias)
    except MlflowException as error:
        if error.error_code in {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}:
            return None
        raise
    champion = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
    return evaluate(champion, val)["business_profit_eur"]


def promote_if_better(challenger: dict, model_name: str, alias: str, val: pd.DataFrame) -> bool:
    """Register the challenger and move the alias only if it beats the champion."""
    current = champion_profit(model_name, alias, val)
    challenger_profit = challenger["business_profit_eur"]
    promoted = current is None or challenger_profit > current

    if promoted:
        version = mlflow.register_model(challenger["model_uri"], model_name).version
        MlflowClient().set_registered_model_alias(model_name, alias, version)
        print(f"Promoted {challenger['name']} to {model_name} v{version} (@{alias}).")
    else:
        print(f"Kept the current @{alias}: {current:.0f} EUR >= {challenger_profit:.0f} EUR.")

    MlflowClient().set_tag(challenger["run_id"], "promoted", str(promoted).lower())
    return promoted


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
) -> None:
    """Train model using Feast historical features and promote @champion in MLflow."""
    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    data = load_training_data(entity_input, feast_repo)
    cutoff = pd.Timestamp(cutoff_date, tz="UTC")
    train = data[data["event_timestamp"] < cutoff]
    val = data[data["event_timestamp"] >= cutoff]
    print(f"Train: {len(train)} rows, {train[TARGET].sum()} positives")
    print(f"Validation: {len(val)} rows, {val[TARGET].sum()} positives")

    results = [train_candidate(name, train, val, cutoff) for name in make_candidates()]
    best = max(results, key=lambda result: result["business_profit_eur"])
    print(f"Best candidate: {best['name']}")
    promote_if_better(best, model_name, champion_alias, val)


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
    )
