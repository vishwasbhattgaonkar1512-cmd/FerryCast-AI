"""Machine learning forecasting models for FerryCast-AI."""

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor


def build_random_forest() -> RandomForestRegressor:
    """Random Forest Regressor tuned for 15-min ferry demand."""
    return RandomForestRegressor(
        n_estimators=80,
        max_depth=14,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )


def build_gradient_boosting() -> HistGradientBoostingRegressor:
    """Histogram-based Gradient Boosting Regressor for fast, accurate tabular forecasting."""
    return HistGradientBoostingRegressor(
        max_iter=150,
        max_depth=8,
        learning_rate=0.08,
        min_samples_leaf=20,
        random_state=42,
    )
