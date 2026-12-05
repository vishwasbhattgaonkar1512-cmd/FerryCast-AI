"""Unit tests for evaluation metrics and uncertainty intervals."""

import numpy as np

from src.evaluation.metrics import evaluate_predictions, peak_miss_rate, wape
from src.evaluation.uncertainty import (
    apply_prediction_interval,
    compute_residual_quantiles,
    evaluate_interval_coverage,
)


def test_metrics_handle_zeros():
    y_true = np.array([0.0, 10.0, 20.0])
    y_pred = np.array([1.0, 10.0, 18.0])
    res = evaluate_predictions(y_true, y_pred, peak_threshold=15.0)
    assert res["MAE"] == 1.0
    assert res["WAPE_pct"] == 10.0
    assert res["Forecast_Accuracy_pct"] == 90.0
    assert peak_miss_rate(y_true, y_pred, 15.0) == 0.0


def test_uncertainty_intervals_non_negative():
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_pred = np.array([12.0, 18.0, 32.0, 38.0, 48.0])
    q_lo, q_hi = compute_residual_quantiles(y_true, y_pred, interval_level=0.90)
    lo, hi = apply_prediction_interval(np.array([1.0]), q_lo, q_hi)
    assert lo[0] >= 0.0
    assert hi[0] >= lo[0]
    cov = evaluate_interval_coverage(y_true, y_pred + q_lo, y_pred + q_hi)
    assert 0.0 <= cov["Empirical_Coverage_pct"] <= 100.0
