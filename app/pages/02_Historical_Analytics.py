"""Page 2: Historical Analytics."""

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.charts import plot_historical_series
from app.components.sidebar import load_cleaned_data, render_sidebar_brand

st.set_page_config(page_title="Historical Analytics | FerryCast-AI", page_icon="📈", layout="wide")
render_sidebar_brand()

st.title("📈 Historical Analytics")

df = load_cleaned_data()
obs = df[df["is_observed"] == 1].copy()

min_date = obs["Timestamp"].min().date()
max_date = obs["Timestamp"].max().date()
date_range = st.date_input("Select Date Range", value=(max_date.replace(year=max_date.year - 1), max_date), min_value=min_date, max_value=max_date)

if len(date_range) == 2:
    start_d, end_d = date_range
    filtered = obs[(obs["Timestamp"].dt.date >= start_d) & (obs["Timestamp"].dt.date <= end_d)]
else:
    filtered = obs

st.caption("Note: The time-series chart below displays up to the latest 3,000 observed intervals within the selected date range for responsiveness.")
st.plotly_chart(plot_historical_series(filtered.tail(3000), "Historical Demand (Up to Latest 3,000 Observed Intervals in Range)"), width="stretch")

col1, col2 = st.columns(2)
with col1:
    hourly = filtered.groupby(filtered["Timestamp"].dt.hour)[["Sales Count", "Redemption Count"]].mean().reset_index()
    hourly = hourly.rename(columns={"Timestamp": "Hour"})
    fig_hr = px.bar(hourly, x="Hour", y=["Sales Count", "Redemption Count"], barmode="group", title="Average Demand by Hour of Day")
    st.plotly_chart(fig_hr, width="stretch")

with col2:
    monthly = filtered.groupby(filtered["Timestamp"].dt.month)[["Sales Count", "Redemption Count"]].mean().reset_index()
    monthly = monthly.rename(columns={"Timestamp": "Month"})
    fig_mo = px.line(monthly, x="Month", y=["Sales Count", "Redemption Count"], markers=True, title="Average Demand by Month")
    st.plotly_chart(fig_mo, width="stretch")
