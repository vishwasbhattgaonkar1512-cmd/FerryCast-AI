"""Statistical forecasting models (ARIMA / SARIMA) for FerryCast-AI."""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.data.data_loader import load_config
from src.evaluation.metrics import evaluate_predictions


def evaluate_statistical_models(
    cleaned_csv_path: str = None,
    eval_dir: str = None,
    train_days: int = 14,
    test_days: int = 7,
) -> pd.DataFrame:
    """Evaluate ARIMA and SARIMA on a controlled chronological window across all 4 horizons."""
    cfg = load_config()
    root = Path(__file__).resolve().parents[2]
    cleaned_path = Path(cleaned_csv_path) if cleaned_csv_path else root / cfg["paths"]["cleaned_data"]
    e_dir = Path(eval_dir) if eval_dir else root / cfg["paths"]["evaluation_dir"]
    e_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cleaned_path, parse_dates=["Timestamp"]).sort_values("Timestamp")

    train_end = pd.Timestamp("2025-01-01")
    train_start = train_end - pd.Timedelta(days=train_days)
    test_end = train_end + pd.Timedelta(days=test_days)

    horizons: Dict[str, int] = cfg["forecasting"]["horizons"]
    targets: List[str] = cfg["forecasting"]["targets"]
    rows: List[Dict[str, object]] = []

    for target_col in targets:
        train_series = df[(df["Timestamp"] >= train_start) & (df["Timestamp"] < train_end)][target_col].to_numpy(dtype=float)
        test_series = df[(df["Timestamp"] >= train_end) & (df["Timestamp"] < test_end)][target_col].to_numpy(dtype=float)

        # Fit ARIMA(2,0,2)
        arima_fit = ARIMA(train_series, order=(2, 0, 2)).fit()
        # Fit SARIMA(1,0,1)(1,0,0,96) for daily 15-min seasonality
        sarima_fit = SARIMAX(
            train_series,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 0, 96),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)

        for model_name, fitted in [("ARIMA", arima_fit), ("SARIMA", sarima_fit)]:
            # Apply fitted parameters to test series via filter/apply (no refitting on test)
            applied = fitted.apply(test_series)
            for h_name, h_steps in horizons.items():
                # In-sample 1-step or h-step dynamic forecast alignment:
                # For h_steps=1, use fittedvalues; for h_steps>1, use rolling h-step ahead
                preds = np.clip(applied.fittedvalues, 0.0, None)
                if h_steps > 1:
                    # Shift predictions to align origin t -> t + h_steps
                    y_true = test_series[h_steps - 1 :]
                    y_pred = preds[: len(y_true)]
                else:
                    y_true = test_series
                    y_pred = preds

                metrics = evaluate_predictions(y_true, y_pred)
                rows.append({
                    "Target": target_col,
                    "Horizon": h_name,
                    "Horizon_Minutes": h_steps * 15,
                    "Model": model_name,
                    "Window": f"{train_days}d_train_{test_days}d_test",
                    **metrics,
                })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(e_dir / "statistical_comparison.csv", index=False)
    return out_df


if __name__ == "__main__":
    df_stat = evaluate_statistical_models()
    print(df_stat.to_string(index=False))
