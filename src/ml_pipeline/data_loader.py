
import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    dataset = fetch_california_housing(as_frame=True)

    features = dataset.data
    target = dataset.target

    return features, target
