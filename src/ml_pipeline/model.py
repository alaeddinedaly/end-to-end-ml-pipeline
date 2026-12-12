from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

from src.ml_pipeline.preprocessing import create_preprocessor


def create_model_pipeline():
    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("regressor", LinearRegression())
    ])