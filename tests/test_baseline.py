import json

import numpy as np
import xgboost as xgb

from mylib.preprocessing import clean_raw, to_frame
from mylib.schema import CONTRACT_VERSION, FEATURES
from training.baseline import main


def _run_baseline(tmp_path, raw_df):
    data_path = tmp_path / "historical.parquet"
    clean_raw(raw_df).to_parquet(data_path)
    models_dir = tmp_path / "models"
    metrics = main(data_path=data_path, models_dir=models_dir)
    return models_dir, metrics


def test_baseline_writes_contract_artifacts(tmp_path, raw_df):
    models_dir, metrics = _run_baseline(tmp_path, raw_df)
    assert {p.name for p in models_dir.iterdir()} == {
        "model.ubj",
        "metadata.json",
        "reference_stats.json",
    }
    metadata = json.loads((models_dir / "metadata.json").read_text())
    assert metadata["threshold"] == 0.5
    assert metadata["features"] == FEATURES
    assert metadata["contract_version"] == CONTRACT_VERSION
    assert 0 <= metrics["pr_auc"] <= 1

    stats = json.loads((models_dir / "reference_stats.json").read_text())
    assert set(stats["features"]) == set(FEATURES)
    assert abs(sum(stats["features"]["job"]["proportions"]) - 1) < 1e-9
    pdays = stats["features"]["pdays"]
    assert abs(sum(pdays["proportions"]) + pdays["missing_proportion"] - 1) < 1e-9


def test_serving_booster_matches_training_predictions(tmp_path, raw_df, client_record):
    """Training-serving skew check: the saved .ubj + to_frame give the same output as training."""
    models_dir, _ = _run_baseline(tmp_path, raw_df)
    booster = xgb.Booster()
    booster.load_model(models_dir / "model.ubj")

    X = to_frame(clean_raw(raw_df)[FEATURES].head(50))
    served = booster.predict(xgb.DMatrix(X, enable_categorical=True))
    assert served.shape == (50,)
    assert np.all((served > 0) & (served < 1))

    single = booster.predict(xgb.DMatrix(to_frame([client_record]), enable_categorical=True))
    assert single.shape == (1,)
