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
    """Load a saved model artifact (.joblib)."""
    if models_dir is None:
        models_dir = Path(__file__).resolve().parents[2] / "models" / "trained"
    slug = "sales" if "Sales" in target_col else "redemption"
    path = models_dir / f"{model_name}_{slug}_{horizon}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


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
