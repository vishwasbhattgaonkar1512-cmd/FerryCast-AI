"""High-level forecast engine combining feature lookup, model inference, uncertainty, and alerts."""

from pathlib import Path
from typing import Dict

import pandas as pd

from src.features.feature_engineering import engineer_features
from src.forecasting.peak_detection import classify_demand_level, compute_demand_thresholds
from src.forecasting.recommendations import generate_recommendations
from src.models.model_predictor import load_model_artifact, predict_from_features


HORIZON_MINUTES = {"H1": 15, "H2": 30, "H3": 60, "H4": 120}


def run_forecast(
    featured_df: pd.DataFrame,
    origin_timestamp: pd.Timestamp,
    target_col: str,
    model_name: str,
    horizon: str,
    models_dir: Path = None,
    artifact: Dict[str, object] = None,
    thresholds: Dict[str, float] = None,
) -> Dict[str, object]:
    """Run end-to-end forecast for a given origin timestamp, target, model, and horizon."""
    row = featured_df[featured_df["Timestamp"] == origin_timestamp]
    if row.empty:
        raise ValueError(f"Origin timestamp {origin_timestamp} not found in dataset.")

    if artifact is None:
        artifact = load_model_artifact(model_name, target_col, horizon, models_dir=models_dir)
    pred_out = predict_from_features(artifact, row.iloc[[0]])

    if thresholds is None:
        observed_series = featured_df.loc[featured_df["is_observed"] == 1, target_col]
        thresholds = compute_demand_thresholds(observed_series)
    alert = classify_demand_level(pred_out["prediction"], thresholds)

    current_val = float(row.iloc[0][target_col])
    recs = generate_recommendations(
        target_col=target_col,
        predicted_value=pred_out["prediction"],
        lower_bound=pred_out["lower_bound"],
        upper_bound=pred_out["upper_bound"],
        demand_level=alert["level"],
        current_value=current_val,
    )

    target_ts = origin_timestamp + pd.Timedelta(minutes=HORIZON_MINUTES[horizon])
    return {
        "origin_timestamp": origin_timestamp,
        "target_timestamp": target_ts,
        "target_col": target_col,
        "model_name": model_name,
        "horizon": horizon,
        "current_value": current_val,
        **pred_out,
        "alert": alert,
        "thresholds": thresholds,
        "recommendations": recs,
    }
