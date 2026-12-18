"""Shared training helpers for Milestone 2 (used by src/02_train_model.py and the sandbox)."""

from __future__ import annotations

import gc

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.features import ALL_FEATURES, ENTITY_KEY, TIMESTAMP_COL

TARGET_COL = "churned_within_30d"
FEATURE_VIEW_NAME = "employee_churn_features"
CATEGORICAL_FEATURES = ["department", "seniority_level", "work_mode"]
NUMERIC_FEATURES = [f for f in ALL_FEATURES if f not in CATEGORICAL_FEATURES]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RETENTION_SAVINGS_EUR = 13_000.0  # 15,000 replacement cost avoided - 2,000 intervention cost
INTERVENTION_COST_EUR = 2_000.0


# --------------------------------------------------------------------------- data
def fetch_training_frame(
    store, entity_df: pd.DataFrame, chunk_size: int = 2_000, verbose: bool = True
) -> pd.DataFrame:
    """Point-in-time join via Feast, in chunks so the file offline store fits in memory.

    Feast's file store joins each entity row against all rows of the same employee before
    filtering by timestamp, so one call over all 211k rows needs a lot of RAM. Chunking by
    rows gives exactly the same result with bounded memory.
    """
    feature_refs = [f"{FEATURE_VIEW_NAME}:{name}" for name in ALL_FEATURES]
    parts = []
    for start in range(0, len(entity_df), chunk_size):
        chunk = entity_df.iloc[start : start + chunk_size]
        parts.append(store.get_historical_features(entity_df=chunk, features=feature_refs).to_df())
        gc.collect()
        done = min(start + chunk_size, len(entity_df))
        if verbose and (done % 20_000 < chunk_size or done == len(entity_df)):
            print(f"  Feast historical features: {done:,}/{len(entity_df):,} rows", flush=True)
    df = pd.concat(parts, ignore_index=True)
    assert len(df) == len(entity_df), "Feast join changed the row count"
    return df.sort_values([ENTITY_KEY, TIMESTAMP_COL]).reset_index(drop=True)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select model inputs with stable dtypes (floats for numerics so NULLs never break)."""
    x = df[MODEL_FEATURES].copy()
    for col in NUMERIC_FEATURES:
        x[col] = x[col].astype("float64")
    for col in CATEGORICAL_FEATURES:
        x[col] = x[col].astype("object")
    return x


def temporal_split(df: pd.DataFrame, cutoff_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict chronological split: train < cutoff <= validation (no random shuffling)."""
    cutoff = pd.Timestamp(cutoff_date, tz="UTC")
    ts = pd.to_datetime(df[TIMESTAMP_COL], utc=True)
    return df[ts < cutoff].copy(), df[ts >= cutoff].copy()


# ------------------------------------------------------------------------- models
def _preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )


def build_logistic_regression(params: dict | None = None) -> Pipeline:
    params = {"C": 0.5, "class_weight": "balanced", "max_iter": 2000, **(params or {})}
    return Pipeline(
        [("prep", _preprocessor(scale_numeric=True)), ("model", LogisticRegression(**params))]
    )


def build_lightgbm(params: dict | None = None) -> Pipeline:
    params = {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "class_weight": "balanced",
        "n_jobs": 2,
        "random_state": 42,
        "verbose": -1,
        **(params or {}),
    }
    return Pipeline(
        [("prep", _preprocessor(scale_numeric=False)), ("model", LGBMClassifier(**params))]
    )


MODEL_BUILDERS = {
    "logistic_regression": build_logistic_regression,
    "lightgbm": build_lightgbm,
}


# ------------------------------------------------------------------------ metrics
def business_profit(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Business Profit (EUR) = TP * 13,000 - FP * 2,000."""
    _, fp, _, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR)


def best_profit_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Decision threshold that maximises business profit on the validation set."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    profits = [business_profit(y_true, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(profits))])


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "business_profit_eur": business_profit(y_true, y_pred),
        "decision_threshold": float(threshold),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


# -------------------------------------------------------------------- importance
def feature_importance(pipe: Pipeline) -> pd.Series:
    names = pipe.named_steps["prep"].get_feature_names_out()
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = np.abs(model.coef_).ravel()
    return pd.Series(values, index=names).sort_values(ascending=False)


def plot_feature_importance(pipe: Pipeline, title: str, path: str, top_n: int = 15) -> None:
    imp = feature_importance(pipe).head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.index, imp.values, color="#2a6fdb")
    ax.set_title(title)
    ax.set_xlabel("importance")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
