"""Page 1: Executive Overview."""

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.charts import plot_historical_series
from app.components.metric_cards import render_demand_badge
from app.components.sidebar import (
    get_cached_model_artifact,
    get_cached_thresholds,
    load_best_models,
    load_featured_data,
    render_sidebar_brand,
)
from src.forecasting.forecast_engine import run_forecast

st.set_page_config(page_title="Executive Overview | FerryCast-AI", page_icon="📊", layout="wide")
render_sidebar_brand()

st.title("📊 Executive Overview")

df = load_featured_data()
obs = df[df["is_observed"] == 1]
best_models = load_best_models()

latest_ts = df["Timestamp"].max()
st.info(
    f"Forecasts are generated using historical Toronto Island Ferry ticket data available through "
    f"{latest_ts.strftime('%B %d, %Y')}. This application does not currently consume a live operational data feed."
)
best_sales_model = best_models.get("sales_H1", {}).get("best_model", "GradientBoosting")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Observed 15-Min Intervals", f"{len(obs):,}")
c2.metric("Total Historical Sales", f"{int(obs['Sales Count'].sum()):,}")
c3.metric("Total Historical Redemptions", f"{int(obs['Redemption Count'].sum()):,}")
c4.metric("Latest Timestamp", str(latest_ts))

c5, c6, c7, c8 = st.columns(4)
c5.metric("Avg Sales / Observed Interval", f"{obs['Sales Count'].mean():.1f}")
c6.metric("Avg Redemptions / Observed Interval", f"{obs['Redemption Count'].mean():.1f}")
c7.metric("Selected H1 Sales Model", best_sales_model)

try:
    art = get_cached_model_artifact(best_sales_model, "Sales Count", "H1")
    thresh = get_cached_thresholds("Sales Count")
    fc = run_forecast(df, latest_ts, "Sales Count", best_sales_model, "H1", artifact=art, thresholds=thresh)
    c8.metric("Next 15-Min Sales Forecast", f"{fc['prediction']:.0f}")
    render_demand_badge(fc["alert"]["level"], fc["alert"]["color"], fc["alert"]["description"])
except Exception as exc:
    c8.metric("Next 15-Min Sales Forecast", "N/A")
    st.info(f"Model artifacts are loading or not yet trained: {exc}")

st.divider()
recent = df.tail(96 * 7)  # Last 7 days
st.plotly_chart(plot_historical_series(recent, "Last 7 Days — Sales vs. Redemption Count"), width="stretch")
