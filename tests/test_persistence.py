
import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from src.ml_pipeline.persistence import save_model, load_model


def test_save_and_load_model(tmp_path):
    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 6],
    ])
    y = np.array([3, 5, 7, 9, 11])

    model = RandomForestRegressor(
        n_estimators=10,
        random_state=42
    )
    model.fit(X, y)

    file_path = tmp_path / "models" / "model.joblib"

    save_model(model, file_path)
    loaded_model = load_model(file_path)

    original_predictions = model.predict(X)
    loaded_predictions = loaded_model.predict(X)

    assert np.allclose(
        original_predictions,
        loaded_predictions
    )


def test_load_missing_model_raises_error(tmp_path):
    file_path = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError):
        load_model(file_path)
