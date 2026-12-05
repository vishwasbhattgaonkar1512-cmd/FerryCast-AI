"""Unit tests for leakage-free feature engineering."""

import pandas as pd

from src.features.feature_engineering import build_supervised_dataset, engineer_features


def test_build_supervised_dataset_no_future_leakage():
    df = pd.DataFrame({
        "Timestamp": pd.date_range("2025-01-01 10:00:00", periods=20, freq="15min"),
        "Sales Count": list(range(20)),
        "Redemption Count": list(range(10, 30)),
        "is_observed": [1] * 20,
    })
    feat = engineer_features(df)
    X, y, ts = build_supervised_dataset(feat, "Sales Count", horizon_steps=1)

    # First valid row has origin at index 8 (because lag_8 needs 8 prior rows)
    # Target y at origin i=8 must be Sales Count at i=9 (value 9)
    assert y.iloc[0] == 9
    assert X["Sales Count"].iloc[0] == 8
    assert ts.iloc[0] == pd.Timestamp("2025-01-01 12:15:00")
