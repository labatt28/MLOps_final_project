from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class Predictor:
    """Loads XGBoost model and metadata once at startup (lifespan).

    Falls back to a deterministic dummy mode (probability=0.5) when
    USE_DUMMY_MODEL is truthy or model artifacts are missing.
    """

    def __init__(self, model_dir: str | Path = "models") -> None:
        self.model_dir = Path(model_dir)
        self.booster: xgb.Booster | None = None
        self.metadata: dict[str, Any] = {}
        self.model_version: str = "dummy"
        self.threshold: float = 0.5
        self.platt_a: float = 1.0
        self.platt_b: float = 0.0
        self.is_dummy: bool = True

        force_dummy = os.environ.get("USE_DUMMY_MODEL", "").lower() in {
            "1",
            "true",
            "yes",
        }
        model_path = self.model_dir / "model.ubj"
        metadata_path = self.model_dir / "metadata.json"

        if not force_dummy and model_path.exists() and metadata_path.exists():
            self._load_artifacts(model_path, metadata_path)

    def _load_artifacts(self, model_path: Path, metadata_path: Path) -> None:
        booster = xgb.Booster()
        booster.load_model(str(model_path))

        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.booster = booster
        self.metadata = metadata
        self.model_version = str(metadata["model_version"])
        self.threshold = float(metadata["threshold"])
        self.platt_a = float(metadata.get("platt_a", 1.0))
        self.platt_b = float(metadata.get("platt_b", 0.0))
        self.is_dummy = False

    def _calibrate(self, raw_prob: float) -> float:
        clipped = float(np.clip(raw_prob, 1e-6, 1.0 - 1e-6))
        log_odds = math.log(clipped / (1.0 - clipped))
        return _sigmoid(self.platt_a * log_odds + self.platt_b)

    def _predict_single_result(self, probability: float) -> dict[str, Any]:
        prediction = int(probability >= self.threshold)
        return {
            "probability": round(probability, 6),
            "prediction": prediction,
            "label": "yes" if prediction == 1 else "no",
            "threshold": self.threshold,
            "model_version": self.model_version,
        }

    def predict(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.is_dummy or self.booster is None:
            return [self._predict_single_result(0.5) for _ in records]

        from mylib.preprocessing import to_frame

        df = to_frame(records)
        dmatrix = xgb.DMatrix(df, enable_categorical=True)
        raw_probs = self.booster.predict(dmatrix)

        return [self._predict_single_result(self._calibrate(float(p))) for p in raw_probs]

    def explain(self, record: dict[str, Any], top_k: int = 8) -> dict[str, Any]:
        """Compute top-k Tree SHAP contributions in log-odds via mylib.explain.

        In dummy mode returns a zero-contribution stub. With a real model, delegates to
        mylib.explain.contributions and aligns `probability` with Platt calibration.
        """
        if self.is_dummy or self.booster is None:
            features = list(record.keys())[:top_k]
            return {
                "probability": 0.5,
                "base_value": 0.0,
                "contributions": [
                    {"feature": feat, "value": record[feat], "shap": 0.0} for feat in features
                ],
            }

        try:
            from mylib.explain import contributions
        except ModuleNotFoundError as exc:
            if exc.name == "mylib.explain":
                raise NotImplementedError(
                    "mylib.explain.contributions is not available yet (pending Block 4)."
                ) from exc
            raise

        from mylib.preprocessing import to_frame

        df = to_frame([record])
        explanation = contributions(self.booster, df, top_k=top_k)
        raw_prob = float(self.booster.predict(xgb.DMatrix(df, enable_categorical=True))[0])
        calibrated_prob = round(self._calibrate(raw_prob), 6)
        return {**explanation, "probability": calibrated_prob}
