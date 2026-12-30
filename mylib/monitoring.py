"""Monitoring logic (pure functions): reference statistics for drift.

Block 1 only builds the reference (models/reference_stats.json). psi(), fairness_by_group()
and StreamSimulator arrive in block 5 and reuse this binning.
"""

import numpy as np
import pandas as pd

from mylib.schema import CATEGORICAL, CATEGORIES, NUMERIC

N_BINS = 10


def _numeric_reference(values: np.ndarray, n_bins: int = N_BINS) -> dict:
    values = np.asarray(values, dtype=float)
    present = values[~np.isnan(values)]
    # Quantile edges: each bin holds ~10 % of the reference data. Repeated edges are merged.
    # Only the inner cut points are stored (JSON has no infinity): the first and last bins are
    # open, (-inf, c1) and [ck, inf).
    cut_points = np.unique(np.quantile(present, np.linspace(0, 1, n_bins + 1)[1:-1]))
    counts, _ = np.histogram(present, bins=[-np.inf, *cut_points, np.inf])
    return {
        "type": "numeric",
        "cut_points": cut_points.tolist(),
        "proportions": (counts / len(values)).tolist(),
        "missing_proportion": float(np.isnan(values).mean()),
    }


def _categorical_reference(values: pd.Series, categories: list[str]) -> dict:
    counts = pd.Series(values).astype(str).value_counts()
    return {
        "type": "categorical",
        "categories": categories,
        "proportions": [float(counts.get(c, 0) / len(values)) for c in categories],
    }


def reference_stats(X: pd.DataFrame, probabilities: np.ndarray) -> dict:
    """Distribution of each feature and of the predicted probability on the reference data.

    X must be the output of preprocessing.to_frame (pdays already NaN for 999).
    The JSON keys are part of the contract.
    """
    features = {col: _numeric_reference(X[col].to_numpy()) for col in NUMERIC}
    features |= {col: _categorical_reference(X[col], CATEGORIES[col]) for col in CATEGORICAL}
    return {
        "n_rows": len(X),
        "features": features,
        "prediction": _numeric_reference(probabilities),
    }
