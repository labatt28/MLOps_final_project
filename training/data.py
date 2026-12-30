"""Loading and splitting the historical data (shared by baseline and Optuna training)."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from mylib.preprocessing import to_frame
from mylib.schema import TARGET

SEED = 42
TEST_SIZE = 0.20


def load_splits(
    path: Path = Path("data/historical.parquet"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified hold-out: the test set keeps the same positive rate as the full data."""
    df = pd.read_parquet(path)
    X, y = to_frame(df), df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
