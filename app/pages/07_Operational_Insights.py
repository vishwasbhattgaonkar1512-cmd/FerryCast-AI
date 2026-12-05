"""Page 7: Operational Insights."""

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

st.set_page_config(page_title="Operational Insights | FerryCast-AI", page_icon="🧭", layout="wide")
render_sidebar_brand()

st.title("🧭 Operational Insights & Recommendations")
st.caption("Decision-support guidance for Parks, Forestry & Recreation staff. This system does not autonomously control ferry scheduling.")

df = load_featured_data()
latest_ts = df["Timestamp"].max()

target_col = st.selectbox("Target", ["Sales Count", "Redemption Count"])
horizon = st.selectbox("Horizon", ["H1", "H2", "H3", "H4"])

art = get_cached_model_artifact("GradientBoosting", target_col, horizon)
thresh = get_cached_thresholds(target_col)
fc = run_forecast(df, latest_ts, target_col, "GradientBoosting", horizon, artifact=art, thresholds=thresh)
render_demand_badge(fc["alert"]["level"], fc["alert"]["color"], fc["alert"]["description"])

st.subheader("Recommended Operational Actions")
for rec in fc["recommendations"]:
    st.markdown(f"- {rec}")
