import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from mylib.predictor import Predictor, _sigmoid


def test_dummy_predictor_when_artifacts_missing(tmp_path: Path) -> None:
    predictor = Predictor(model_dir=tmp_path)

    assert predictor.is_dummy is True
    assert predictor.model_version == "dummy"
    assert predictor.threshold == 0.5

    results = predictor.predict([{"age": 35}, {"age": 62}])
    assert len(results) == 2
    for res in results:
        assert res == {
            "probability": 0.5,
            "prediction": 1,
            "label": "yes",
            "threshold": 0.5,
            "model_version": "dummy",
        }


def test_dummy_predictor_forced_by_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("USE_DUMMY_MODEL", "true")
    predictor = Predictor(model_dir=tmp_path)
    assert predictor.is_dummy is True
    assert predictor.predict([{"age": 25}])[0]["probability"] == 0.5


def test_sigmoid_numerical_stability() -> None:
    assert np.isclose(_sigmoid(0.0), 0.5)
    assert _sigmoid(1000.0) == 1.0
    assert _sigmoid(-1000.0) == 0.0


def test_real_predictor_loads_artifacts_and_applies_threshold(tmp_path: Path, monkeypatch) -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x1": rng.normal(size=20), "x2": rng.normal(size=20)})
    y = (X["x1"] > 0).astype(int)
    dtrain = xgb.DMatrix(X, label=y)
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 2}, dtrain, 3)

    booster.save_model(str(tmp_path / "model.ubj"))
    metadata = {
        "model_version": "1",
        "threshold": 0.25,
        "platt_a": 1.0,
        "platt_b": 0.0,
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    fake_prep = types.ModuleType("mylib.preprocessing")
    fake_prep.to_frame = lambda recs: pd.DataFrame(recs)
    monkeypatch.setitem(sys.modules, "mylib.preprocessing", fake_prep)
    monkeypatch.delenv("USE_DUMMY_MODEL", raising=False)

    predictor = Predictor(model_dir=tmp_path)
    assert predictor.is_dummy is False
    assert predictor.model_version == "1"
    assert predictor.threshold == 0.25

    out = predictor.predict([{"x1": 2.0, "x2": 0.0}, {"x1": -2.0, "x2": 0.0}])
    assert len(out) == 2
    assert all(
        set(item.keys()) == {"probability", "prediction", "label", "threshold", "model_version"}
        for item in out
    )
    assert out[0]["probability"] > out[1]["probability"]
    assert out[0]["model_version"] == "1"
    assert out[0]["threshold"] == 0.25
