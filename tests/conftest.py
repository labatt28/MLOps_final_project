"""Synthetic data with the same columns and categories as the raw UCI file (no download needed)."""

import numpy as np
import pandas as pd
import pytest

from mylib.schema import CATEGORIES


def make_raw(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame(
        {
            "age": rng.integers(18, 90, n),
            "job": rng.choice(CATEGORIES["job"], n),
            "marital": rng.choice(CATEGORIES["marital"], n),
            "education": rng.choice(CATEGORIES["education"], n),
            "default": rng.choice(CATEGORIES["default"], n),
            "housing": rng.choice(CATEGORIES["housing"], n),
            "loan": rng.choice(CATEGORIES["loan"], n),
            "contact": rng.choice(CATEGORIES["contact"], n),
            "month": rng.choice(["may", "jun", "jul"], n),
            "day_of_week": rng.choice(["mon", "tue", "wed"], n),
            "duration": rng.integers(0, 1000, n),
            "campaign": rng.integers(1, 10, n),
            "pdays": np.where(rng.random(n) < 0.9, 999, rng.integers(0, 20, n)),
            "previous": rng.integers(0, 3, n),
            "poutcome": rng.choice(CATEGORIES["poutcome"], n),
            "emp.var.rate": rng.normal(0, 1.5, n).round(1),
            "cons.price.idx": rng.normal(93.5, 0.6, n).round(3),
            "cons.conf.idx": rng.normal(-40, 4, n).round(1),
            "euribor3m": rng.uniform(0.6, 5.0, n).round(3),
            "nr.employed": rng.normal(5160, 70, n).round(1),
        }
    )
    # Positive class (~15 %) depends on euribor3m so the model has something to learn.
    logit = -1.0 - 0.8 * raw["euribor3m"] + rng.normal(0, 0.5, n)
    raw["y"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "yes", "no")
    return raw


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return make_raw()


@pytest.fixture
def client_record() -> dict:
    return {
        "age": 41,
        "job": "technician",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "campaign": 2,
        "pdays": 999,
        "previous": 0,
        "poutcome": "nonexistent",
        "emp_var_rate": -1.8,
        "cons_price_idx": 92.89,
        "cons_conf_idx": -46.2,
        "euribor3m": 1.3,
        "nr_employed": 5099.1,
    }
