
import pandas as pd

from src.ml_pipeline.data_split import split_data


def test_split_data_sizes():
    X = pd.DataFrame({
        "feature": range(100)
    })
    y = pd.Series(range(100))

    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20


def test_split_data_reproducibility():
    X = pd.DataFrame({
        "feature": range(100)
    })
    y = pd.Series(range(100))

    first = split_data(X, y)
    second = split_data(X, y)

    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
    pd.testing.assert_series_equal(first[2], second[2])
    pd.testing.assert_series_equal(first[3], second[3])


def test_features_and_targets_stay_aligned():
    X = pd.DataFrame({
        "feature": range(100)
    })
    y = pd.Series(range(100))

    X_train, X_test, y_train, y_test = split_data(X, y)

    assert (X_train["feature"].to_numpy() == y_train.to_numpy()).all()
    assert (X_test["feature"].to_numpy() == y_test.to_numpy()).all()
