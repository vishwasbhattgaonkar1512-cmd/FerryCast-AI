"""Leakage-free feature engineering for short-term ferry demand forecasting."""

from typing import List, Tuple

import numpy as np
import pandas as pd


DEFAULT_LAGS = [1, 2, 4, 8]
DEFAULT_WINDOWS = [4, 8, 12]


def add_temporal_features(df: pd.DataFrame, timestamp_col: str = "Timestamp") -> pd.DataFrame:
    """Add calendar and cyclical temporal features."""
    out = df.copy()
    ts = pd.to_datetime(out[timestamp_col])

    out["hour"] = ts.dt.hour
    out["minute"] = ts.dt.minute
    out["dayofweek"] = ts.dt.day_of_week
    out["day"] = ts.dt.day
    out["month"] = ts.dt.month
    out["quarter"] = ts.dt.quarter
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["dayofyear"] = ts.dt.day_of_year

    # Cyclical encodings
    hour_frac = out["hour"] + out["minute"] / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hour_frac / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour_frac / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7.0)
    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    cols: List[str] = None,
    lags: List[int] = None,
    windows: List[int] = None,
) -> pd.DataFrame:
    """Add strictly causal lag and rolling window features for each target column.

    At forecast origin t, lag_k is value at t - k, and rolling_w is computed
    over [t - w + 1, ..., t] (using only historical/current observations at origin t).
    """
    if cols is None:
        cols = ["Sales Count", "Redemption Count"]
    if lags is None:
        lags = DEFAULT_LAGS
    if windows is None:
        windows = DEFAULT_WINDOWS

    out = df.copy()
    for col in cols:
        prefix = "sales" if "Sales" in col else "redemp"
        # Current value at origin t is also a valid feature for predicting t + h (h >= 1)
        for lag in lags:
            out[f"{prefix}_lag_{lag}"] = out[col].shift(lag)

        for w in windows:
            roll = out[col].rolling(window=w, min_periods=1)
            out[f"{prefix}_roll_mean_{w}"] = roll.mean()
            out[f"{prefix}_roll_std_{w}"] = roll.std().fillna(0.0)
            out[f"{prefix}_roll_max_{w}"] = roll.max()
            out[f"{prefix}_roll_min_{w}"] = roll.min()

    # Cross-target relationship at origin t
    if "Sales Count" in out.columns and "Redemption Count" in out.columns:
        out["sales_minus_redemp"] = out["Sales Count"] - out["Redemption Count"]
        out["sales_redemp_ratio"] = (out["Sales Count"] + 1.0) / (out["Redemption Count"] + 1.0)

    return out


def engineer_features(
    df: pd.DataFrame,
    timestamp_col: str = "Timestamp",
    lags: List[int] = None,
    windows: List[int] = None,
) -> pd.DataFrame:
    """Run full feature engineering pipeline on a chronologically sorted 15-min DataFrame."""
    out = add_temporal_features(df, timestamp_col=timestamp_col)
    out = add_lag_and_rolling_features(out, lags=lags, windows=windows)
    return out


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return list of model input feature columns (excluding Timestamp and target_y)."""
    exclude = {"Timestamp", "target_y"}
    return [c for c in df.columns if c not in exclude]


def build_supervised_dataset(
    featured_df: pd.DataFrame,
    target_col: str,
    horizon_steps: int,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Create (X, y, target_timestamps) for a specific target and horizon.

    Shifts `target_col` by `-horizon_steps` so that row t predicts `t + horizon_steps`.
    Drops rows with NaN features or NaN future target.
    """
    df = featured_df.copy()
    df["target_y"] = df[target_col].shift(-horizon_steps)
    df["target_timestamp"] = df["Timestamp"].shift(-horizon_steps)

    df = df.dropna().reset_index(drop=True)
    feature_cols = [c for c in get_feature_columns(df) if c != "target_timestamp"]
    X = df[feature_cols]
    y = df["target_y"]
    target_ts = pd.to_datetime(df["target_timestamp"])
    return X, y, target_ts
