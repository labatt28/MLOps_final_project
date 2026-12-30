"""Baseline model: a small XGBoost (10 trees, no tuning) with every artifact of the contract.

It exists so that the serving lane (API, GUI, Docker, CI/CD) can work before the Optuna model.
Usage: uv run python -m training.baseline
"""

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

from mylib.monitoring import reference_stats
from mylib.schema import CONTRACT_VERSION, FEATURES
from training.data import SEED, load_splits

MODELS_DIR = Path("models")
THRESHOLD = 0.5  # provisional: the real one comes from the cost on out-of-fold predictions


def git_sha() -> str:
    if sha := os.environ.get("GITHUB_SHA"):
        return sha
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip() or "unknown"
    except FileNotFoundError:
        return "unknown"


def train_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=10,
        max_depth=3,
        learning_rate=0.3,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="aucpr",
        random_state=SEED,
    )
    model.fit(X_train, y_train)
    return model


def main(data_path: Path = Path("data/historical.parquet"), models_dir: Path = MODELS_DIR) -> dict:
    X_train, X_test, y_train, y_test = load_splits(data_path)
    model = train_baseline(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "pr_auc": float(average_precision_score(y_test, proba)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "f1": float(f1_score(y_test, proba >= THRESHOLD)),
        "positive_rate": float(y_test.mean()),
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    # Native XGBoost format (Universal Binary JSON), not pickle.
    model.get_booster().save_model(models_dir / "model.ubj")

    metadata = {
        "model_name": "bank-marketing-xgb",
        "model_version": "baseline",
        "run_id": None,
        "git_sha": git_sha(),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "threshold": THRESHOLD,
        # Platt scaling: p = 1 / (1 + exp(-(platt_a * margin + platt_b))), margin = log-odds.
        # a = 1, b = 0 is the identity (no calibration yet).
        "platt_a": 1.0,
        "platt_b": 0.0,
        "features": FEATURES,
        "test_metrics": metrics,
        "contract_version": CONTRACT_VERSION,
    }
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    train_proba = model.predict_proba(X_train)[:, 1]
    stats = reference_stats(X_train, train_proba)
    (models_dir / "reference_stats.json").write_text(json.dumps(stats, indent=2))

    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
