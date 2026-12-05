"""Data cleaning and preprocessing for FerryCast-AI."""

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from src.data.data_loader import load_config, load_raw_data


def clean_ferry_data(
    df: pd.DataFrame,
    timestamp_col: str = "Timestamp",
    sales_col: str = "Sales Count",
    redemption_col: str = "Redemption Count",
    freq: str = "15min",
) -> pd.DataFrame:
    """Clean and regularize the raw ferry ticket dataset onto a 15-minute grid.

    - Parses Timestamp to datetime and sorts chronologically.
    - Aggregates any duplicate timestamps by summing counts (none exist in raw,
      but handled defensively).
    - Clamps any negative counts to 0 (none exist in raw, handled defensively).
    - Reindexes onto a complete 15-minute grid and adds `is_observed` (1 for
      originally recorded intervals, 0 for reconstructed non-operating/zero-activity
      intervals).
    """
    cleaned = df.copy()
    cleaned[timestamp_col] = pd.to_datetime(cleaned[timestamp_col], errors="coerce")
    cleaned = cleaned.dropna(subset=[timestamp_col])

    # Sort chronologically and handle any duplicate timestamps defensively
    cleaned = cleaned.sort_values(timestamp_col)
    if cleaned[timestamp_col].duplicated().any():
        cleaned = (
            cleaned.groupby(timestamp_col, as_index=False)[[sales_col, redemption_col]]
            .sum()
        )
    else:
        cleaned = cleaned[[timestamp_col, sales_col, redemption_col]].copy()

    # Ensure numeric and non-negative
    for col in [sales_col, redemption_col]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0).clip(lower=0)

    cleaned["is_observed"] = 1
    cleaned = cleaned.set_index(timestamp_col)

    # Reindex onto complete 15-minute grid
    full_index = pd.date_range(cleaned.index.min(), cleaned.index.max(), freq=freq)
    cleaned = cleaned.reindex(full_index)
    cleaned.index.name = timestamp_col

    cleaned["is_observed"] = cleaned["is_observed"].fillna(0).astype(int)
    cleaned[sales_col] = cleaned[sales_col].fillna(0).astype(int)
    cleaned[redemption_col] = cleaned[redemption_col].fillna(0).astype(int)

    return cleaned.reset_index()


def run_preprocessing(
    raw_path: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Load raw data, clean it, and save to data/processed/cleaned_dataset.csv."""
    cfg = load_config()
    project_root = Path(__file__).resolve().parents[2]

    if output_path is None:
        output_path = project_root / cfg["paths"]["cleaned_data"]
    else:
        output_path = Path(output_path)

    raw_df = load_raw_data(filepath=raw_path, parse_dates=True)
    cleaned_df = clean_ferry_data(
        raw_df,
        timestamp_col=cfg["data"]["timestamp_col"],
        sales_col=cfg["data"]["sales_col"],
        redemption_col=cfg["data"]["redemption_col"],
        freq=cfg["data"]["frequency"],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)
    return cleaned_df
