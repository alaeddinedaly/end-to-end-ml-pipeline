
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from src.ml_pipeline.model import create_dummy_model
from src.ml_pipeline.model import create_model_pipeline


def test_create_model_pipeline():
    model = create_model_pipeline()

    assert isinstance(model, Pipeline)


def test_pipeline_contains_expected_steps():
    model = create_model_pipeline()

    assert "preprocessor" in model.named_steps
    assert "regressor" in model.named_steps
    assert isinstance(model.named_steps["regressor"], LinearRegression)


def test_pipeline_can_train_and_predict():
    X = pd.DataFrame({
        "income": [1, 2, 3, 4, 5, 6],
        "population": [100, 200, 300, 400, 500, 600]
    })

    y = pd.Series([2, 4, 6, 8, 10, 12])

    model = create_model_pipeline()
    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(y)
    assert np.isfinite(predictions).all()

def test_dummy_model_predicts_training_mean():
    model = create_dummy_model()

    X = np.array([[1], [2], [3], [4]])
    y = np.array([10, 20, 30, 40])

    model.fit(X, y)

    predictions = model.predict(X)

    assert np.allclose(predictions, 25)