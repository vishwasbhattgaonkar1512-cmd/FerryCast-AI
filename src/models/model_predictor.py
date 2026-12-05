"""Model loading and single-origin inference for FerryCast-AI."""

from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd

from src.evaluation.uncertainty import apply_prediction_interval


def load_model_artifact(
    model_name: str,
    target_col: str,
    horizon: str,
    models_dir: Path = None,
) -> Dict[str, object]:
    """Load a saved model artifact (.joblib), or train & cache it on-demand if missing."""
    if models_dir is None:
        models_dir = Path(__file__).resolve().parents[2] / "models" / "trained"
    slug = "sales" if "Sales" in target_col else "redemption"
    path = models_dir / f"{model_name}_{slug}_{horizon}.joblib"
    if path.exists():
        return joblib.load(path)

    # On-demand fallback for clean-clone deployments (e.g. Streamlit Community Cloud)
    from src.data.data_loader import load_config
    from src.evaluation.uncertainty import compute_residual_quantiles
    from src.features.feature_engineering import build_supervised_dataset, engineer_features
    from src.models.baseline_models import MovingAverageForecaster, NaiveForecaster, build_linear_model
    from src.models.machine_learning_models import build_gradient_boosting, build_random_forest

    cfg = load_config()
    root = Path(__file__).resolve().parents[2]
    df = pd.read_csv(root / cfg["paths"]["cleaned_data"], parse_dates=["Timestamp"])
    feat_df = engineer_features(df, lags=cfg["forecasting"]["lags"], windows=cfg["forecasting"]["rolling_windows"])
    h_steps = cfg["forecasting"]["horizons"][horizon]
    X, y, target_ts = build_supervised_dataset(feat_df, target_col, h_steps)

    train_mask = target_ts < pd.Timestamp("2024-01-01")
    cal_mask = (target_ts >= pd.Timestamp("2024-01-01")) & (target_ts < pd.Timestamp("2025-01-01"))
    X_train, y_train = X[train_mask], y[train_mask]
    X_cal, y_cal = X[cal_mask], y[cal_mask]

    ma_col = f"{'sales' if slug == 'sales' else 'redemp'}_roll_mean_4"
    builders = {
        "Naive": lambda: NaiveForecaster(target_col=target_col),
        "MovingAverage": lambda: MovingAverageForecaster(col_name=ma_col),
        "LinearRegression": build_linear_model,
        "RandomForest": lambda: build_random_forest() if len(X_train) < 50000 else __import__("sklearn.ensemble", fromlist=["RandomForestRegressor"]).RandomForestRegressor(n_estimators=25, max_depth=12, max_samples=50000, n_jobs=1, random_state=42),
        "GradientBoosting": build_gradient_boosting,
    }
    if model_name not in builders:
        raise FileNotFoundError(f"Unknown model '{model_name}' and artifact not found: {path}")

    model = builders[model_name]()
    model.fit(X_train, y_train)
    cal_pred = np.clip(model.predict(X_cal), 0.0, None)
    q_low, q_high = compute_residual_quantiles(y_cal.to_numpy(), cal_pred, cfg["forecasting"]["interval_level"])

    artifact = {
        "model": model,
        "q_low": q_low,
        "q_high": q_high,
        "interval_level": cfg["forecasting"]["interval_level"],
        "feature_cols": X_train.columns.tolist(),
        "target_col": target_col,
        "horizon": horizon,
        "horizon_steps": h_steps,
        "peak_threshold": float(np.percentile(y_train, cfg["alerts"]["high_percentile"])),
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return artifact


def predict_from_features(
    artifact: Dict[str, object],
    X_row: pd.DataFrame,
) -> Dict[str, float]:
    """Generate point prediction and prediction interval for a single origin row."""
    feature_cols = artifact["feature_cols"]
    model = artifact["model"]
    pred = float(np.clip(model.predict(X_row[feature_cols])[0], 0.0, None))
    lo, hi = apply_prediction_interval(
        np.array([pred]),
        artifact["q_low"],
        artifact["q_high"],
    )
    return {
        "prediction": round(pred, 2),
        "lower_bound": round(float(lo[0]), 2),
        "upper_bound": round(float(hi[0]), 2),
        "interval_width": round(float(hi[0] - lo[0]), 2),
    }
