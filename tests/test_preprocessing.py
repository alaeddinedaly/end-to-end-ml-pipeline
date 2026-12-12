import numpy as np
import pandas as pd

from src.ml_pipeline.preprocessing import create_preprocessor


def test_create_preprocessor():
    preprocessor = create_preprocessor()

    assert preprocessor is not None


def test_preprocessor_standardizes_features():
    X = pd.DataFrame({
        "income": [1, 2, 3, 4, 5],
        "population": [100, 200, 300, 400, 500]
    })

    preprocessor = create_preprocessor()
    transformed = preprocessor.fit_transform(X)

    assert np.allclose(transformed.mean(axis=0), 0)
    assert np.allclose(transformed.std(axis=0), 1)