"""Page 5: Peak Demand Alerts."""

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.metric_cards import render_demand_badge
from app.components.sidebar import (
    get_cached_model_artifact,
    get_cached_thresholds,
    load_featured_data,
    render_sidebar_brand,
)
from src.forecasting.forecast_engine import run_forecast

st.set_page_config(page_title="Peak Demand Alerts | FerryCast-AI", page_icon="🚨", layout="wide")
render_sidebar_brand()

st.title("🚨 Peak Demand Alerts")
st.info("Note: Alert levels are statistical demand percentiles from historical data, not verified vessel capacity or safety limits.")

df = load_featured_data()
latest_ts = df["Timestamp"].max()

target_col = st.selectbox("Target", ["Sales Count", "Redemption Count"])
model_name = st.selectbox("Model", ["GradientBoosting", "RandomForest", "LinearRegression"])

thresh = get_cached_thresholds(target_col)
cols = st.columns(4)
for idx, h in enumerate(["H1", "H2", "H3", "H4"]):
    art = get_cached_model_artifact(model_name, target_col, h)
    fc = run_forecast(df, latest_ts, target_col, model_name, h, artifact=art, thresholds=thresh)
    with cols[idx]:
        st.metric(f"{h} ({fc['target_timestamp'].strftime('%H:%M')})", f"{fc['prediction']:.0f}")
        render_demand_badge(fc["alert"]["level"], fc["alert"]["color"], fc["alert"]["description"])

st.divider()
st.subheader("Historical Statistical Thresholds (Observed Intervals)")
t_col1, t_col2, t_col3 = st.columns(3)
t_col1.metric("Elevated (75th Percentile)", f"{fc['thresholds']['elevated']:.0f} tickets")
t_col2.metric("High (90th Percentile)", f"{fc['thresholds']['high']:.0f} tickets")
t_col3.metric("Critical (95th Percentile)", f"{fc['thresholds']['critical']:.0f} tickets")
