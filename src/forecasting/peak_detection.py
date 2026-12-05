"""Statistical peak-demand detection for FerryCast-AI.

Note: Alert levels represent statistical demand percentiles from historical
data, NOT verified vessel capacity or safety limits.
"""

from typing import Dict

import numpy as np
import pandas as pd


def compute_demand_thresholds(series: pd.Series) -> Dict[str, float]:
    """Compute data-driven demand thresholds from historical observed intervals."""
    vals = series.dropna().to_numpy(dtype=float)
    return {
        "elevated": round(float(np.percentile(vals, 75)), 2),
        "high": round(float(np.percentile(vals, 90)), 2),
        "critical": round(float(np.percentile(vals, 95)), 2),
    }


def classify_demand_level(
    predicted_value: float,
    thresholds: Dict[str, float],
) -> Dict[str, str]:
    """Classify predicted demand into Normal, Elevated, High, or Critical."""
    if predicted_value >= thresholds["critical"]:
        return {
            "level": "Critical Demand",
            "color": "#dc2626",
            "description": "Forecast exceeds the 95th historical percentile (statistical peak).",
        }
    if predicted_value >= thresholds["high"]:
        return {
            "level": "High Demand",
            "color": "#ea580c",
            "description": "Forecast is between the 90th and 95th historical percentiles.",
        }
    if predicted_value >= thresholds["elevated"]:
        return {
            "level": "Elevated Demand",
            "color": "#d97706",
            "description": "Forecast is between the 75th and 90th historical percentiles.",
        }
    return {
        "level": "Normal Demand",
        "color": "#16a34a",
        "description": "Forecast is within typical historical demand (below 75th percentile).",
    }
