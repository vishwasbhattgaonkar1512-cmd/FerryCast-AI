"""Data validation utilities for FerryCast-AI."""

from typing import Dict, List

import pandas as pd


def validate_cleaned_data(
    df: pd.DataFrame,
    timestamp_col: str = "Timestamp",
    sales_col: str = "Sales Count",
    redemption_col: str = "Redemption Count",
) -> Dict[str, object]:
    """Validate cleaned dataset invariants."""
    errors: List[str] = []

    required_cols = [timestamp_col, sales_col, redemption_col, "is_observed"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return {"valid": False, "errors": errors}

    ts = pd.to_datetime(df[timestamp_col], errors="coerce")
    if ts.isna().any():
        errors.append("Null/unparseable timestamps found.")
    if not ts.is_monotonic_increasing:
        errors.append("Timestamps are not monotonically increasing.")
    if ts.duplicated().any():
        errors.append("Duplicate timestamps found.")

    diffs = ts.diff().dropna()
    if not (diffs == pd.Timedelta(minutes=15)).all():
        errors.append("Irregular 15-minute intervals detected.")

    for col in [sales_col, redemption_col]:
        if df[col].isna().any():
            errors.append(f"Null values found in {col}.")
        if (df[col] < 0).any():
            errors.append(f"Negative values found in {col}.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "rows": int(len(df)),
        "observed_rows": int((df["is_observed"] == 1).sum()),
        "reconstructed_rows": int((df["is_observed"] == 0).sum()),
    }
