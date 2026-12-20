from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from src.ml_pipeline.preprocessing import create_preprocessor
from sklearn.ensemble import RandomForestRegressor
from src.ml_pipeline.feature_engineering import HousingFeatureEngineer

def create_model_pipeline():
    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("regressor", LinearRegression())
    ])


def create_dummy_model():
    return DummyRegressor(strategy="mean")


def create_random_forest_model():
    return RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )


def create_regularized_random_forest_model():
    return RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

def create_engineered_random_forest_model():
    return Pipeline([
        ("feature_engineering", HousingFeatureEngineer()),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

def create_production_model():
    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("regressor", create_regularized_random_forest_model())
    ])