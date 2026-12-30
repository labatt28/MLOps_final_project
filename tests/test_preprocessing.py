import numpy as np
import pandas as pd
import pytest

from mylib.preprocessing import age_group, clean_raw, to_frame
from mylib.schema import CATEGORIES, FEATURES, TARGET


def test_clean_raw_renames_drops_and_encodes_target(raw_df):
    df = clean_raw(raw_df)
    assert list(df.columns) == FEATURES + [TARGET]
    assert "duration" not in df.columns
    assert set(df[TARGET].unique()) <= {0, 1}
    assert len(df) == len(raw_df)


def test_clean_raw_fails_if_a_column_is_missing(raw_df):
    with pytest.raises(ValueError, match="euribor3m"):
        clean_raw(raw_df.drop(columns="euribor3m"))


def test_to_frame_from_api_records(client_record):
    df = to_frame([client_record])
    assert list(df.columns) == FEATURES
    assert df["age"].dtype == "float64"
    assert np.isnan(df.loc[0, "pdays"])  # 999 = never contacted -> missing
    assert list(df["job"].cat.categories) == CATEGORIES["job"]


def test_to_frame_keeps_real_pdays(client_record):
    df = to_frame([client_record | {"pdays": 6}])
    assert df.loc[0, "pdays"] == 6


def test_to_frame_reorders_columns(client_record):
    reversed_record = dict(reversed(list(client_record.items())))
    assert list(to_frame([reversed_record]).columns) == FEATURES


def test_to_frame_same_result_for_dataframe_and_records(raw_df):
    df = clean_raw(raw_df)
    from_df = to_frame(df)
    from_records = to_frame(df[FEATURES].to_dict(orient="records"))
    pd.testing.assert_frame_equal(from_df, from_records)


def test_to_frame_rejects_unknown_category(client_record):
    with pytest.raises(ValueError, match="job"):
        to_frame([client_record | {"job": "astronaut"}])


def test_to_frame_rejects_missing_feature(client_record):
    record = dict(client_record)
    del record["loan"]
    with pytest.raises(ValueError, match="loan"):
        to_frame([record])


def test_age_group_boundaries():
    assert list(age_group(np.array([18, 29, 30, 59, 60, 90]))) == [
        "<30",
        "<30",
        "30-59",
        "30-59",
        ">=60",
        ">=60",
    ]
