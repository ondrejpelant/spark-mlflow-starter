"""Milestone 2: Leak-free training via Feast, MLflow tracking & @champion promotion.

Steps:
1. Load the labeled entity spine `(emp_id, event_timestamp, churned_within_30d)` from T0.
2. Pull point-in-time-correct features via `FeatureStore.get_historical_features(...)`
   (in chunks, so it fits into Docker memory).
3. Strict chronological split at `--cutoff-date` (train < cutoff <= validation).
4. Train Logistic Regression (baseline) and LightGBM (challenger) pipelines.
5. Evaluate roc_auc, f1 and business_profit_eur (TP*13,000 - FP*2,000) on validation with a
   profit-optimal decision threshold; log params, metrics, feature-importance PNG and model
   signature to MLflow.
6. Champion gate: register the best run and move `@champion` only if it beats the current
   champion's business profit (tie-break: roc_auc).
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")  # no git binary in the container

import mlflow  # noqa: E402
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from skops import io as skops_io

from src.common.config import Settings
from src.common.features import ENTITY_KEY, TIMESTAMP_COL
from src.common.modeling import (
    INTERVENTION_COST_EUR,
    MODEL_BUILDERS,
    MODEL_FEATURES,
    RETENTION_SAVINGS_EUR,
    TARGET_COL,
    best_profit_threshold,
    evaluate,
    fetch_training_frame,
    plot_feature_importance,
    prepare_features,
    temporal_split,
)

PRIMARY_METRIC = "business_profit_eur"


def load_training_data(entity_input: Path, feast_repo: Path, chunk_size: int) -> pd.DataFrame:
    from feast import FeatureStore

    spine = pd.read_parquet(entity_input, columns=[ENTITY_KEY, TIMESTAMP_COL, TARGET_COL])
    spine[TIMESTAMP_COL] = pd.to_datetime(spine[TIMESTAMP_COL], utc=True)
    print(f"Entity spine: {len(spine):,} rows, churn rate {spine[TARGET_COL].mean():.2%}")
    store = FeatureStore(repo_path=str(feast_repo))
    return fetch_training_frame(store, spine, chunk_size=chunk_size)


def train_and_log(
    family: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    cutoff_date: str,
) -> dict:
    """Train one model family, log everything to MLflow, return its run summary."""
    x_train, y_train = prepare_features(train), train[TARGET_COL].astype(int).to_numpy()
    x_val, y_val = prepare_features(val), val[TARGET_COL].astype(int).to_numpy()

    pipe = MODEL_BUILDERS[family]()
    with mlflow.start_run(run_name=family) as run:
        pipe.fit(x_train, y_train)
        proba = pipe.predict_proba(x_val)[:, 1]
        threshold = best_profit_threshold(y_val, proba)
        metrics = evaluate(y_val, proba, threshold)

        model_params = {
            f"model__{k}": v
            for k, v in pipe.named_steps["model"].get_params().items()
            if isinstance(v, (int, float, str, bool)) or v is None
        }
        mlflow.log_params(
            {
                "model_family": family,
                "cutoff_date": cutoff_date,
                "n_train_rows": len(train),
                "n_val_rows": len(val),
                "train_positive_rate": round(float(y_train.mean()), 5),
                "val_positive_rate": round(float(y_val.mean()), 5),
                "features": ",".join(MODEL_FEATURES),
                "retention_savings_eur": RETENTION_SAVINGS_EUR,
                "intervention_cost_eur": INTERVENTION_COST_EUR,
                **model_params,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.set_tag("decision_threshold", str(threshold))

        with tempfile.TemporaryDirectory() as tmp:
            png = str(Path(tmp) / f"feature_importance_{family}.png")
            plot_feature_importance(pipe, f"Feature importance - {family}", png)
            mlflow.log_artifact(png)

        signature = infer_signature(x_val.head(500), pipe.predict_proba(x_val.head(500))[:, 1])
        # MLflow 3 saves sklearn models with skops; trust the (own) types this pipeline uses.
        trusted_types = skops_io.get_untrusted_types(data=skops_io.dumps(pipe))
        model_info = mlflow.sklearn.log_model(
            sk_model=pipe,
            skops_trusted_types=trusted_types,
            name="model",
            signature=signature,
            input_example=x_val.head(5),
            metadata={"decision_threshold": threshold},
        )

    print(
        f"[{family}] roc_auc={metrics['roc_auc']:.4f} f1={metrics['f1']:.4f} "
        f"profit=EUR {metrics['business_profit_eur']:,.0f} (threshold {threshold:.2f}, "
        f"TP={metrics['tp']:.0f}, FP={metrics['fp']:.0f})"
    )
    return {
        "family": family,
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
        "metrics": metrics,
    }


def _with_retries(fn, attempts: int = 4, wait_s: float = 5.0):
    """Retry transient MLflow server errors (e.g. a busy server dropping the connection)."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except MlflowException as exc:
            if attempt == attempts or "already exists" in str(exc):
                raise
            print(f"MLflow request failed ({exc.__class__.__name__}), retry {attempt}...")
            time.sleep(wait_s)


def best_existing_run(experiment_name: str) -> dict:
    """Best finished run of the experiment (by business profit), for --promote-only."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise SystemExit(f"Experiment '{experiment_name}' not found - run training first.")
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{PRIMARY_METRIC} DESC", "metrics.roc_auc DESC"],
        max_results=1,
    )
    if not runs:
        raise SystemExit(f"No finished runs in '{experiment_name}' - run training first.")
    best = runs[0]
    family = best.data.params.get("model_family", best.info.run_name)
    print(
        f"Best existing run: {family} ({best.info.run_id}) "
        f"profit=EUR {best.data.metrics[PRIMARY_METRIC]:,.0f}"
    )
    return {
        "family": family,
        "run_id": best.info.run_id,
        "model_uri": f"runs:/{best.info.run_id}/model",
        "metrics": best.data.metrics,
    }


def _is_better(new: dict[str, float], old: dict[str, float]) -> bool:
    if new[PRIMARY_METRIC] != old.get(PRIMARY_METRIC, float("-inf")):
        return new[PRIMARY_METRIC] > old.get(PRIMARY_METRIC, float("-inf"))
    return new["roc_auc"] > old.get("roc_auc", float("-inf"))


def champion_gate(best: dict, model_name: str, champion_alias: str) -> None:
    """Register + move @champion only if the challenger beats the current champion."""
    client = MlflowClient()
    try:
        champion = client.get_model_version_by_alias(model_name, champion_alias)
        champ_metrics = client.get_run(champion.run_id).data.metrics
        print(
            f"Current @{champion_alias}: v{champion.version} "
            f"profit=EUR {champ_metrics.get(PRIMARY_METRIC, float('nan')):,.0f} "
            f"roc_auc={champ_metrics.get('roc_auc', float('nan')):.4f}"
        )
    except MlflowException:
        champion, champ_metrics = None, {}
        print(f"No @{champion_alias} yet for '{model_name}'.")

    if champion is not None and not _is_better(best["metrics"], champ_metrics):
        print(
            f"Challenger {best['family']} did NOT beat the champion -> keeping v{champion.version}."
        )
        return

    version = _with_retries(lambda: mlflow.register_model(best["model_uri"], model_name))
    threshold = str(best["metrics"]["decision_threshold"])
    client.set_model_version_tag(model_name, version.version, "decision_threshold", threshold)
    client.set_model_version_tag(model_name, version.version, "model_family", best["family"])
    client.set_registered_model_alias(model_name, champion_alias, version.version)
    print(f"Promoted {best['family']} -> {model_name} v{version.version} @{champion_alias}")


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
    chunk_size: int = 2_000,
    promote_only: bool = False,
) -> None:
    """Train model using Feast historical features and promote @champion in MLflow."""
    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    if promote_only:
        champion_gate(best_existing_run(experiment_name), model_name, champion_alias)
        return
    mlflow.set_experiment(experiment_name)

    df = load_training_data(entity_input, feast_repo, chunk_size)
    train, val = temporal_split(df, cutoff_date)
    print(
        f"Temporal split @ {cutoff_date}: train {len(train):,} rows "
        f"({int(train[TARGET_COL].sum()):,} pos, {train[TARGET_COL].mean():.2%}) | "
        f"val {len(val):,} rows ({int(val[TARGET_COL].sum()):,} pos, "
        f"{val[TARGET_COL].mean():.2%})"
    )

    results = [train_and_log(family, train, val, cutoff_date) for family in MODEL_BUILDERS]
    best = max(results, key=lambda r: (r["metrics"][PRIMARY_METRIC], r["metrics"]["roc_auc"]))
    print(f"Best candidate this run: {best['family']}")
    champion_gate(best, model_name, champion_alias)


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
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2_000,
        help="Entity rows per Feast historical call (lower = less memory, default: 2000).",
    )
    parser.add_argument(
        "--promote-only",
        action="store_true",
        help="Skip training; run the @champion gate on the best existing run.",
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
        chunk_size=args.chunk_size,
        promote_only=args.promote_only,
    )
