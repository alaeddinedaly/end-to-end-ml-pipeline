
import pandas as pd

from src.ml_pipeline.model import create_model_pipeline
from src.ml_pipeline.trainer import train_model
from src.ml_pipeline.evaluator import evaluate_model


def test_evaluate_model_returns_expected_metrics():
    X_train = pd.DataFrame({"income": [1, 2, 3, 4, 5, 6]})
    y_train = pd.Series([2, 4, 6, 8, 10, 12])

    X_test = pd.DataFrame({"income": [7, 8, 9]})
    y_test = pd.Series([14, 16, 18])

    model = train_model(X_train, y_train)

    results = evaluate_model(model, X_test, y_test)

    assert set(results.keys()) == {"mae", "rmse", "r2"}
    assert results["mae"] >= 0
    assert results["rmse"] >= 0
    assert -float("inf") < results["r2"] <= 1
