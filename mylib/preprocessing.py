"""Preprocessing shared by training and serving (one code path: no training-serving skew)."""

import numpy as np
import pandas as pd

from mylib.schema import (
    AGE_BINS,
    AGE_GROUPS,
    CATEGORICAL,
    CATEGORIES,
    DROPPED_RAW_COLUMNS,
    FEATURES,
    NUMERIC,
    PDAYS_NEVER_CONTACTED,
    TARGET,
)


def clean_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw UCI table into FEATURES + y (0/1), keeping the original row order.

    Used only by the training scripts, on the file read from disk.
    """
    df = raw.rename(columns=lambda c: c.replace(".", "_"))
    df = df.drop(columns=DROPPED_RAW_COLUMNS)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")
    df[TARGET] = (df[TARGET] == "yes").astype(int)
    return df[FEATURES + [TARGET]].reset_index(drop=True)


def to_frame(records: list[dict] | pd.DataFrame) -> pd.DataFrame:
    """Build the exact model input: column order, dtypes, fixed categories, pdays 999 -> NaN.

    Accepts the JSON records of the API (list of dicts) or a DataFrame with the FEATURES columns.
    Raises ValueError for missing columns or categories not seen in training.
    """
    df = pd.DataFrame(records) if not isinstance(records, pd.DataFrame) else records.copy()
    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    df = df[FEATURES].copy()

    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
    df["pdays"] = df["pdays"].replace(PDAYS_NEVER_CONTACTED, np.nan)

    for col in CATEGORICAL:
        unseen = set(df[col].dropna().unique()) - set(CATEGORIES[col])
        if unseen:
            raise ValueError(f"Unknown categories in {col}: {sorted(unseen)}")
        df[col] = pd.Categorical(df[col], categories=CATEGORIES[col])

    return df


def age_group(age: pd.Series | np.ndarray) -> pd.Series:
    """Protected attribute for fairness: <30, 30-59, >=60."""
    return pd.cut(pd.Series(age), bins=AGE_BINS, labels=AGE_GROUPS, right=False).astype(str)
