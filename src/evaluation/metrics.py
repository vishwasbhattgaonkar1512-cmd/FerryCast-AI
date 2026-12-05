"""Forecasting evaluation metrics for FerryCast-AI."""

from typing import Dict, Optional

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (handles zero-valued actuals cleanly)."""
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error (0-200%)."""
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(2.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100.0)


def zero_safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE computed only on non-zero actual observations."""
    mask = y_true > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def peak_miss_rate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    peak_threshold: float,
) -> float:
    """Fraction of actual peak events (>= peak_threshold) missed by prediction (< peak_threshold)."""
    actual_peaks = y_true >= peak_threshold
    if not np.any(actual_peaks):
        return 0.0
    missed = y_pred[actual_peaks] < peak_threshold
    return float(np.mean(missed) * 100.0)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    peak_threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Compute full suite of forecasting metrics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)

    wape_val = wape(y_t, y_p)
    res = {
        "MAE": round(mae(y_t, y_p), 4),
        "RMSE": round(rmse(y_t, y_p), 4),
        "WAPE_pct": round(wape_val, 2),
        "sMAPE_pct": round(smape(y_t, y_p), 2),
        "MAPE_nonzero_pct": round(zero_safe_mape(y_t, y_p), 2),
        "Forecast_Accuracy_pct": round(max(0.0, 100.0 - wape_val), 2),
    }
    if peak_threshold is not None:
        res["Peak_Miss_Rate_pct"] = round(peak_miss_rate(y_t, y_p, peak_threshold), 2)
    return res
