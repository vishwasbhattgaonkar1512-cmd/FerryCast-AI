"""Forecast uncertainty quantification using residual quantiles / conformal intervals."""

from typing import Dict, Tuple

import numpy as np


def compute_residual_quantiles(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    interval_level: float = 0.90,
) -> Tuple[float, float]:
    """Compute lower and upper residual quantiles from calibration/validation residuals.

    Residual e = y_true - y_pred.
    """
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    alpha = 1.0 - interval_level
    q_low = float(np.quantile(residuals, alpha / 2.0))
    q_high = float(np.quantile(residuals, 1.0 - alpha / 2.0))
    return q_low, q_high


def apply_prediction_interval(
    y_pred: np.ndarray,
    q_low: float,
    q_high: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply residual quantiles to point predictions and clip lower bound at 0."""
    y_p = np.asarray(y_pred, dtype=float)
    lower = np.clip(y_p + q_low, 0.0, None)
    upper = np.clip(y_p + q_high, 0.0, None)
    return lower, upper


def evaluate_interval_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> Dict[str, float]:
    """Measure empirical coverage (%) and mean interval width."""
    y_t = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    covered = (y_t >= lo) & (y_t <= hi)
    return {
        "Empirical_Coverage_pct": round(float(np.mean(covered) * 100.0), 2),
        "Mean_Interval_Width": round(float(np.mean(hi - lo)), 2),
    }
