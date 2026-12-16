import numpy as np
from sklearn.linear_model import LinearRegression

from src.ml_pipeline.validation import cross_validate_model


def test_cross_validate_model_returns_expected_metrics():
    X = np.array([
        [1, 2], [2, 3], [3, 4], [4, 5], [5, 6],
        [6, 7], [7, 8], [8, 9], [9, 10], [10, 11]
    ])

    y = 2 * X[:, 0] + 3 * X[:, 1]

    model = LinearRegression()

    results = cross_validate_model(model, X, y, cv=5)

    expected_keys = {
        "mae_mean", "mae_std",
        "rmse_mean", "rmse_std",
        "r2_mean", "r2_std"
    }

    assert set(results.keys()) == expected_keys

    assert results["mae_mean"] < 0.0001
    assert results["rmse_mean"] < 0.0001
    assert np.isclose(results["r2_mean"], 1.0)

    assert results["mae_std"] >= 0
    assert results["rmse_std"] >= 0
    assert results["r2_std"] >= 0