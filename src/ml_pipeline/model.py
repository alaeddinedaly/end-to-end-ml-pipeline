from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from src.ml_pipeline.preprocessing import create_preprocessor


def create_model_pipeline():
    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("regressor", LinearRegression())
    ])


def create_dummy_model():
    return DummyRegressor(strategy="mean")