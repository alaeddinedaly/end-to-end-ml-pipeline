
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if (X["AveRooms"] <= 0).any():
            raise ValueError("AveRooms must be greater than zero.")

        if (X["AveOccup"] <= 0).any():
            raise ValueError("AveOccup must be greater than zero.")

        X["BedroomsPerRoom"] = (
            X["AveBedrms"] / X["AveRooms"]
        )

        X["RoomsPerPerson"] = (
            X["AveRooms"] / X["AveOccup"]
        )

        return X
