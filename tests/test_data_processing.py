"""Unit tests for data cleaning and validation."""

import pandas as pd

from src.data.data_cleaning import clean_ferry_data
from src.data.data_validation import validate_cleaned_data


def test_clean_ferry_data_regularizes_grid_and_flags_observed():
    raw = pd.DataFrame({
        "_id": [1, 2],
        "Timestamp": ["2025-01-01 10:00:00", "2025-01-01 10:30:00"],
        "Redemption Count": [10, 20],
        "Sales Count": [12, 25],
    })
    cleaned = clean_ferry_data(raw)
    assert len(cleaned) == 3
    assert cleaned["is_observed"].tolist() == [1, 0, 1]
    assert cleaned.loc[1, "Sales Count"] == 0
    assert cleaned.loc[1, "Redemption Count"] == 0

    val = validate_cleaned_data(cleaned)
    assert val["valid"] is True
    assert val["errors"] == []
