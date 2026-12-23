
import os
from pathlib import Path

import pandas as pd

from src.ml_pipeline.persistence import load_model
from src.ml_pipeline.predictor import predict


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "models"
    / "production_model.joblib"
)


class PredictionService:
    def __init__(self, model_path: Path | str | None = None):
        if model_path is None:
            model_path = os.getenv(
                "ML_MODEL_PATH",
                str(DEFAULT_MODEL_PATH),
            )

        self.model = load_model(model_path)

    def predict(self, features: dict) -> float:
        input_data = pd.DataFrame([features])
        prediction = predict(self.model, input_data)
        return float(prediction[0])
