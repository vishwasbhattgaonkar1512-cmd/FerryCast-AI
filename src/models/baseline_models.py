"""Baseline forecasting models for FerryCast-AI."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class NaiveForecaster(BaseEstimator, RegressorMixin):
    """Predicts the target's value at forecast origin t."""

    def __init__(self, target_col: str = "Sales Count"):
        self.target_col = target_col

    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(X[self.target_col].to_numpy(dtype=float), 0.0, None)


class MovingAverageForecaster(BaseEstimator, RegressorMixin):
    """Predicts the rolling mean at forecast origin t."""

    def __init__(self, col_name: str = "sales_roll_mean_4"):
        self.col_name = col_name

    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(X[self.col_name].to_numpy(dtype=float), 0.0, None)


def build_linear_model() -> Pipeline:
    """Standardized Ridge/Linear Regression pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=1.0, random_state=42)),
    ])
