import numpy as np
from sklearn.linear_model import LinearRegression

from src.ml_pipeline.predictor import predict


def test_predict_returns_expected_predictions():
    X_train = np.array([[1], [2], [3], [4]])
    y_train = np.array([2, 4, 6, 8])

    model = LinearRegression()
    model.fit(X_train, y_train)

    X_test = np.array([[5], [6]])

    predictions = predict(model, X_test)

    assert np.allclose(predictions, [10, 12])


def test_predict_with_saved_model(tmp_path):
    from src.ml_pipeline.persistence import save_model, load_model
    from src.ml_pipeline.model import create_model_pipeline
    import pandas as pd

    X_train = pd.DataFrame({
        "MedInc": [2.0, 3.0, 4.0, 5.0],
        "HouseAge": [10.0, 20.0, 30.0, 40.0],
    })
    y_train = pd.Series([1.0, 2.0, 3.0, 4.0])

    model = create_model_pipeline()
    model.fit(X_train, y_train)

    path = tmp_path / "model.joblib"
    save_model(model, path)

    loaded_model = load_model(path)

    predictions = predict(loaded_model, X_train)

    assert len(predictions) == len(X_train)
    assert np.isfinite(predictions).all()