"""Page 3: Demand Forecasting."""

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.charts import plot_forecast_with_interval
from app.components.metric_cards import render_demand_badge
from app.components.sidebar import (
    get_cached_model_artifact,
    get_cached_thresholds,
    load_featured_data,
    render_sidebar_brand,
)
from src.forecasting.forecast_engine import run_forecast

st.set_page_config(page_title="Demand Forecasting | FerryCast-AI", page_icon="🔮", layout="wide")
render_sidebar_brand()

st.title("🔮 Demand Forecasting")
st.caption("Forecasts use only historical information available up to the selected forecast origin.")

df = load_featured_data()

col1, col2, col3 = st.columns(3)
target_col = col1.selectbox("Forecast Target", ["Sales Count", "Redemption Count"])
model_name = col2.selectbox("Model", ["GradientBoosting", "RandomForest", "LinearRegression", "MovingAverage", "Naive"])
horizon_label = col3.selectbox("Forecast Horizon", ["H1 (15 min)", "H2 (30 min)", "H3 (1 hour)", "H4 (2 hours)"])
horizon = horizon_label.split(" ")[0]

use_latest = st.checkbox("Use latest available historical timestamp as forecast origin", value=True)
if use_latest:
    origin_ts = df["Timestamp"].max()
else:
    recent_ts = df["Timestamp"].tail(500).tolist()
    origin_ts = st.selectbox("Select Historical Forecast Origin", options=recent_ts, index=len(recent_ts) - 10)

art = get_cached_model_artifact(model_name, target_col, horizon)
thresh = get_cached_thresholds(target_col)
fc = run_forecast(df, origin_ts, target_col, model_name, horizon, artifact=art, thresholds=thresh)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Forecast Origin", str(fc["origin_timestamp"]))
m2.metric("Target Timestamp", str(fc["target_timestamp"]))
m3.metric("Predicted Demand (Estimate)", f"{fc['prediction']:.1f}")
m4.metric("90% Prediction Interval", f"[{fc['lower_bound']:.1f}, {fc['upper_bound']:.1f}]")

st.caption(
    "The point forecast is a statistical estimate, not a guaranteed count. "
    "The 90% prediction interval reflects empirical historical error bounds (clipped at ≥ 0 tickets) "
    "and is not a guaranteed confidence bound."
)

render_demand_badge(fc["alert"]["level"], fc["alert"]["color"], fc["alert"]["description"])

actual_row = df[df["Timestamp"] == fc["target_timestamp"]]
if not actual_row.empty:
    actual_val = float(actual_row.iloc[0][target_col])
    err_val = abs(actual_val - fc["prediction"])
    a1, a2 = st.columns(2)
    a1.metric("Actual Observed Value (Historical)", f"{actual_val:.1f}")
    a2.metric("Absolute Error |Actual - Predicted|", f"{err_val:.1f}")

hist_window = df[df["Timestamp"] <= origin_ts].tail(48)
fig = plot_forecast_with_interval(
    hist_window, target_col, fc["target_timestamp"], fc["prediction"], fc["lower_bound"], fc["upper_bound"]
)
st.plotly_chart(fig, width="stretch")
