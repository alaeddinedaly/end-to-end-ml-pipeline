
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from src.ml_pipeline.model import create_dummy_model
from src.ml_pipeline.model import create_model_pipeline
from sklearn.ensemble import RandomForestRegressor
from src.ml_pipeline.model import create_random_forest_model
from src.ml_pipeline.model import create_regularized_random_forest_model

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


def test_create_random_forest_model():
    model = create_random_forest_model()

    assert isinstance(model, RandomForestRegressor)
    assert model.n_estimators == 100
    assert model.random_state == 42
    assert model.n_jobs == -1


def test_random_forest_can_train_and_predict():
    model = create_random_forest_model()

    X = [[1, 2], [2, 3], [3, 4], [4, 5]]
    y = [10, 20, 30, 40]

    model.fit(X, y)
    predictions = model.predict(X)

    assert len(predictions) == 4


def test_create_regularized_random_forest_model():
    model = create_regularized_random_forest_model()

    assert isinstance(model, RandomForestRegressor)
    assert model.n_estimators == 100
    assert model.max_depth == 20
    assert model.min_samples_leaf == 2
    assert model.random_state == 42
    assert model.n_jobs == -1

def test_engineered_random_forest_model():
    from src.ml_pipeline.model import create_engineered_random_forest_model
    from src.ml_pipeline.feature_engineering import HousingFeatureEngineer

    model = create_engineered_random_forest_model()

    assert isinstance(model, Pipeline)
    assert isinstance(
        model.named_steps["feature_engineering"],
        HousingFeatureEngineer
    )
    assert isinstance(
        model.named_steps["regressor"],
        RandomForestRegressor
    )


def test_engineered_random_forest_can_train_and_predict():
    import pandas as pd

    from src.ml_pipeline.model import create_engineered_random_forest_model

    X = pd.DataFrame({
        "AveRooms": [5.0, 4.0, 6.0, 3.0, 7.0],
        "AveBedrms": [1.0, 2.0, 1.5, 1.0, 2.0],
        "AveOccup": [2.0, 4.0, 3.0, 2.0, 3.5]
    })

    y = pd.Series([2.0, 1.5, 3.0, 1.0, 3.5])

    model = create_engineered_random_forest_model()
    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(y)
    assert all(pd.notna(predictions))