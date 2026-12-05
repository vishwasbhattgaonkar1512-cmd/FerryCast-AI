"""Data loading utilities for FerryCast-AI."""

from pathlib import Path
from typing import Optional, Union

import pandas as pd
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


def load_config(config_path: Optional[Union[str, Path]] = None) -> dict:
    """Load project configuration from YAML."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_raw_data(
    filepath: Optional[Union[str, Path]] = None,
    parse_dates: bool = True,
) -> pd.DataFrame:
    """Load the raw Toronto Island Ferry Tickets CSV without modifying it.

    Parameters
    ----------
    filepath : str or Path, optional
        Path to the raw CSV file. Defaults to the path in config/config.yaml.
    parse_dates : bool, default True
        Whether to parse the Timestamp column as datetime.

    Returns
    -------
    pd.DataFrame
        Raw dataset.
    """
    if filepath is None:
        cfg = load_config()
        project_root = Path(__file__).resolve().parents[2]
        filepath = project_root / cfg["paths"]["raw_data"]
    else:
        filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {filepath}")

    df = pd.read_csv(filepath)
    if parse_dates and "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    return df
