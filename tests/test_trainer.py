
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from src.ml_pipeline.trainer import train_model


def test_train_model_returns_fitted_pipeline():
    X = pd.DataFrame({
        "income": [1, 2, 3, 4, 5, 6],
        "population": [100, 200, 300, 400, 500, 600]
    })

    y = pd.Series([2, 4, 6, 8, 10, 12])

    model = train_model(X, y)

    assert isinstance(model, Pipeline)
    assert hasattr(model.named_steps["regressor"], "estimators_")


def test_trained_model_can_predict():
    X = pd.DataFrame({
        "income": [1, 2, 3, 4, 5, 6],
        "population": [100, 200, 300, 400, 500, 600]
    })

    y = pd.Series([2, 4, 6, 8, 10, 12])

    model = train_model(X, y)
    predictions = model.predict(X)

    assert len(predictions) == len(y)
    assert np.isfinite(predictions).all()
