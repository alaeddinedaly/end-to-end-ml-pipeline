from sklearn.model_selection import train_test_split
import pandas as pd


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )


