"""Chronological rolling-origin (walk-forward) validation for FerryCast-AI."""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.data.data_loader import load_config
from src.evaluation.metrics import evaluate_predictions
from src.features.feature_engineering import build_supervised_dataset, engineer_features
from src.models.machine_learning_models import build_gradient_boosting, build_random_forest


def run_rolling_origin_validation(
    cleaned_csv_path: str = None,
    eval_dir: str = None,
) -> pd.DataFrame:
    """Run expanding-window chronological rolling-origin validation across 2025 quarters."""
    cfg = load_config()
    root = Path(__file__).resolve().parents[2]
    cleaned_path = Path(cleaned_csv_path) if cleaned_csv_path else root / cfg["paths"]["cleaned_data"]
    e_dir = Path(eval_dir) if eval_dir else root / cfg["paths"]["evaluation_dir"]
    e_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cleaned_path, parse_dates=["Timestamp"])
    feat_df = engineer_features(
        df,
        lags=cfg["forecasting"]["lags"],
        windows=cfg["forecasting"]["rolling_windows"],
    )

    folds = [
        ("2025-Q1", pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01")),
        ("2025-Q2", pd.Timestamp("2025-04-01"), pd.Timestamp("2025-07-01")),
        ("2025-Q3", pd.Timestamp("2025-07-01"), pd.Timestamp("2025-10-01")),
        ("2025-Q4", pd.Timestamp("2025-10-01"), pd.Timestamp("2026-01-01")),
    ]

    rows: List[Dict[str, object]] = []
    horizons: Dict[str, int] = cfg["forecasting"]["horizons"]
    targets: List[str] = cfg["forecasting"]["targets"]

    for target_col in targets:
        for h_name, h_steps in horizons.items():
            X, y, target_ts = build_supervised_dataset(feat_df, target_col, h_steps)

            for fold_name, test_start, test_end in folds:
                train_mask = target_ts < test_start
                test_mask = (target_ts >= test_start) & (target_ts < test_end)
                if not test_mask.any():
                    continue

                X_train, y_train = X[train_mask], y[train_mask]
                X_test, y_test = X[test_mask], y[test_mask]
                peak_thresh = float(np.percentile(y_train, cfg["alerts"]["high_percentile"]))

                for model_name, builder in [
                    ("GradientBoosting", build_gradient_boosting),
                ]:
                    model = builder()
                    model.fit(X_train, y_train)
                    preds = np.clip(model.predict(X_test), 0.0, None)
                    metrics = evaluate_predictions(y_test.to_numpy(), preds, peak_threshold=peak_thresh)
                    rows.append({
                        "Fold": fold_name,
                        "Target": target_col,
                        "Horizon": h_name,
                        "Horizon_Minutes": h_steps * 15,
                        "Model": model_name,
                        **metrics,
                    })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(e_dir / "rolling_validation.csv", index=False)
    return out_df


if __name__ == "__main__":
    run_rolling_origin_validation()
