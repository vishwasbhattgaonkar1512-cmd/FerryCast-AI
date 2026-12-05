"""Unit tests for peak detection and operational recommendations."""

import pandas as pd

from src.forecasting.peak_detection import classify_demand_level, compute_demand_thresholds
from src.forecasting.recommendations import generate_recommendations


def test_peak_detection_and_recommendations():
    s = pd.Series([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    thresh = compute_demand_thresholds(s)
    alert = classify_demand_level(120.0, thresh)
    assert alert["level"] == "Critical Demand"

    recs = generate_recommendations("Sales Count", 120.0, 80.0, 160.0, alert["level"], 50.0)
    assert len(recs) >= 2


def test_multi_horizon_alignment_and_persistence(tmp_path):
    import joblib
    from src.features.feature_engineering import build_supervised_dataset, engineer_features
    from src.models.baseline_models import NaiveForecaster
    from src.models.model_predictor import load_model_artifact, predict_from_features

    df = pd.DataFrame({
        "Timestamp": pd.date_range("2025-01-01 10:00:00", periods=30, freq="15min"),
        "Sales Count": list(range(30)),
        "Redemption Count": list(range(10, 40)),
        "is_observed": [1] * 30,
    })
    feat = engineer_features(df)

    for h_name, steps in [("H1", 1), ("H2", 2), ("H3", 4), ("H4", 8)]:
        X, y, ts = build_supervised_dataset(feat, "Sales Count", horizon_steps=steps)
        # Origin at index 8 (12:00:00) -> target must be 12:00:00 + steps*15min
        expected_ts = pd.Timestamp("2025-01-01 12:00:00") + pd.Timedelta(minutes=15 * steps)
        assert ts.iloc[0] == expected_ts
        assert y.iloc[0] == 8 + steps

        model = NaiveForecaster(target_col="Sales Count").fit(X, y)
        artifact = {
            "model": model,
            "q_low": -2.0,
            "q_high": 2.0,
            "feature_cols": X.columns.tolist(),
        }
        joblib.dump(artifact, tmp_path / f"Naive_sales_{h_name}.joblib")
        loaded = load_model_artifact("Naive", "Sales Count", h_name, models_dir=tmp_path)
        out = predict_from_features(loaded, X.iloc[[0]])
        assert out["prediction"] >= 0.0
        assert out["lower_bound"] <= out["prediction"] <= out["upper_bound"]

