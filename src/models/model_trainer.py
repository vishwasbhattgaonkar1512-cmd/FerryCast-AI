"""Model training, calibration, and evaluation pipeline for FerryCast-AI."""

import json
import time
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

from src.data.data_loader import load_config
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.uncertainty import (
    apply_prediction_interval,
    compute_residual_quantiles,
    evaluate_interval_coverage,
)
from src.features.feature_engineering import build_supervised_dataset, engineer_features
from src.models.baseline_models import (
    MovingAverageForecaster,
    NaiveForecaster,
    build_linear_model,
)
from src.models.machine_learning_models import (
    build_gradient_boosting,
    build_random_forest,
)


def _target_slug(target_col: str) -> str:
    return "sales" if "Sales" in target_col else "redemption"


def train_and_evaluate_all(
    cleaned_csv_path: str = None,
    models_dir: str = None,
    eval_dir: str = None,
) -> Dict[str, object]:
    """Train all models across targets and horizons using chronological splits."""
    cfg = load_config()
    root = Path(__file__).resolve().parents[2]

    cleaned_path = Path(cleaned_csv_path) if cleaned_csv_path else root / cfg["paths"]["cleaned_data"]
    m_dir = Path(models_dir) if models_dir else root / cfg["paths"]["models_dir"]
    e_dir = Path(eval_dir) if eval_dir else root / cfg["paths"]["evaluation_dir"]
    m_dir.mkdir(parents=True, exist_ok=True)
    e_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cleaned_path, parse_dates=["Timestamp"])
    feat_df = engineer_features(
        df,
        lags=cfg["forecasting"]["lags"],
        windows=cfg["forecasting"]["rolling_windows"],
    )

    horizons: Dict[str, int] = cfg["forecasting"]["horizons"]
    targets: List[str] = cfg["forecasting"]["targets"]
    interval_level: float = cfg["forecasting"]["interval_level"]

    eval_rows = []
    uncertainty_rows = []
    best_models = {}

    for target_col in targets:
        slug = _target_slug(target_col)
        ma_col = f"{slug if slug == 'sales' else 'redemp'}_roll_mean_4"

        for h_name, h_steps in horizons.items():
            X, y, target_ts = build_supervised_dataset(feat_df, target_col, h_steps)

            train_mask = target_ts < pd.Timestamp("2024-01-01")
            cal_mask = (target_ts >= pd.Timestamp("2024-01-01")) & (target_ts < pd.Timestamp("2025-01-01"))
            test_mask = target_ts >= pd.Timestamp("2025-01-01")

            X_train, y_train = X[train_mask], y[train_mask]
            X_cal, y_cal = X[cal_mask], y[cal_mask]
            X_test, y_test = X[test_mask], y[test_mask]

            # Peak threshold from training data (95th percentile of observed/non-zero or overall)
            peak_threshold = float(np.percentile(y_train, cfg["alerts"]["high_percentile"]))

            model_builders = {
                "Naive": lambda: NaiveForecaster(target_col=target_col),
                "MovingAverage": lambda: MovingAverageForecaster(col_name=ma_col),
                "LinearRegression": build_linear_model,
                "RandomForest": build_random_forest,
                "GradientBoosting": build_gradient_boosting,
            }

            best_mae = float("inf")
            best_model_name = None

            for model_name, builder in model_builders.items():
                t0 = time.perf_counter()
                model = builder()
                model.fit(X_train, y_train)
                train_sec = round(time.perf_counter() - t0, 2)

                # Calibration residuals for 90% prediction intervals
                cal_pred = np.clip(model.predict(X_cal), 0.0, None)
                q_low, q_high = compute_residual_quantiles(y_cal.to_numpy(), cal_pred, interval_level)

                # Out-of-sample test evaluation
                test_pred = np.clip(model.predict(X_test), 0.0, None)
                metrics = evaluate_predictions(y_test.to_numpy(), test_pred, peak_threshold=peak_threshold)

                lo, hi = apply_prediction_interval(test_pred, q_low, q_high)
                cov = evaluate_interval_coverage(y_test.to_numpy(), lo, hi)

                # Save model artifact + calibration quantiles
                artifact = {
                    "model": model,
                    "q_low": q_low,
                    "q_high": q_high,
                    "interval_level": interval_level,
                    "feature_cols": X_train.columns.tolist(),
                    "target_col": target_col,
                    "horizon": h_name,
                    "horizon_steps": h_steps,
                    "peak_threshold": peak_threshold,
                }
                joblib.dump(artifact, m_dir / f"{model_name}_{slug}_{h_name}.joblib")

                eval_rows.append({
                    "Target": target_col,
                    "Horizon": h_name,
                    "Horizon_Minutes": h_steps * 15,
                    "Model": model_name,
                    "Train_Seconds": train_sec,
                    **metrics,
                })
                uncertainty_rows.append({
                    "Target": target_col,
                    "Horizon": h_name,
                    "Model": model_name,
                    "q_low": round(q_low, 2),
                    "q_high": round(q_high, 2),
                    **cov,
                })

                if metrics["MAE"] < best_mae:
                    best_mae = metrics["MAE"]
                    best_model_name = model_name

            best_models[f"{slug}_{h_name}"] = {
                "target": target_col,
                "horizon": h_name,
                "best_model": best_model_name,
                "best_mae": best_mae,
            }
            print(f"[{target_col} | {h_name}] Best: {best_model_name} (MAE={best_mae:.2f})")

    eval_df = pd.DataFrame(eval_rows)
    unc_df = pd.DataFrame(uncertainty_rows)
    eval_df.to_csv(e_dir / "model_comparison.csv", index=False)
    unc_df.to_csv(e_dir / "uncertainty_summary.csv", index=False)
    (e_dir / "best_models.json").write_text(json.dumps(best_models, indent=2), encoding="utf-8")

    return {
        "evaluation": eval_df,
        "uncertainty": unc_df,
        "best_models": best_models,
    }


if __name__ == "__main__":
    train_and_evaluate_all()
