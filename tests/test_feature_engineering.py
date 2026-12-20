
import pandas as pd
import pytest

from src.ml_pipeline.feature_engineering import HousingFeatureEngineer


def test_feature_engineer_creates_expected_features():
    X = pd.DataFrame({
        "AveRooms": [5.0, 4.0],
        "AveBedrms": [1.0, 2.0],
        "AveOccup": [2.0, 4.0]
    })

    transformed = HousingFeatureEngineer().fit_transform(X)

    assert "BedroomsPerRoom" in transformed.columns
    assert "RoomsPerPerson" in transformed.columns

    assert transformed.loc[0, "BedroomsPerRoom"] == 0.2
    assert transformed.loc[0, "RoomsPerPerson"] == 2.5


def test_transformer_does_not_modify_original_data():
    X = pd.DataFrame({
        "AveRooms": [5.0],
        "AveBedrms": [1.0],
        "AveOccup": [2.0]
    })

    original = X.copy()

    HousingFeatureEngineer().fit_transform(X)

    pd.testing.assert_frame_equal(X, original)


def test_transformer_rejects_zero_rooms():
    X = pd.DataFrame({
        "AveRooms": [0.0],
        "AveBedrms": [1.0],
        "AveOccup": [2.0]
    })

    with pytest.raises(ValueError):
        HousingFeatureEngineer().fit_transform(X)


def test_transformer_rejects_zero_occupancy():
    X = pd.DataFrame({
        "AveRooms": [5.0],
        "AveBedrms": [1.0],
        "AveOccup": [0.0]
    })

    with pytest.raises(ValueError):
        HousingFeatureEngineer().fit_transform(X)
