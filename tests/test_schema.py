import pytest
from pydantic import ValidationError

from mylib.schema import CATEGORICAL, FEATURES, NUMERIC, ClientFeatures, ExplainRequest


def test_features_split_into_numeric_and_categorical():
    assert len(FEATURES) == 17
    assert set(NUMERIC) | set(CATEGORICAL) == set(FEATURES)
    assert not set(NUMERIC) & set(CATEGORICAL)


def test_client_features_field_order_matches_contract():
    assert list(ClientFeatures.model_fields) == FEATURES


def test_valid_client_is_accepted(client_record):
    assert ClientFeatures(**client_record).job == "technician"


@pytest.mark.parametrize(
    "field, value",
    [("job", "astronaut"), ("age", 12), ("campaign", 0), ("contact", "email")],
)
def test_invalid_values_are_rejected(client_record, field, value):
    with pytest.raises(ValidationError):
        ClientFeatures(**(client_record | {field: value}))


def test_explain_request_defaults_top_k(client_record):
    assert ExplainRequest(**client_record).top_k == 8
