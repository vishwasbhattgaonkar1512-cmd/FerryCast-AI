"""FerryCast-AI Streamlit Home Page."""

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.sidebar import render_sidebar_brand

st.set_page_config(
    page_title="FerryCast-AI | Toronto Island Ferry Forecasting",
    page_icon="⛴️",
    layout="wide",
)

render_sidebar_brand()

st.title("⛴️ FerryCast-AI")
st.subheader("Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System")

st.markdown(
    """
Welcome to **FerryCast-AI**, developed for **Toronto Government Parks, Forestry & Recreation**.

Use the sidebar navigation to explore:
1. **Executive Overview** — High-level historical KPIs and latest forecast summary.
2. **Historical Analytics** — Temporal, hourly, daily, monthly, and seasonal demand patterns.
3. **Demand Forecasting** — Interactive multi-horizon (15m, 30m, 1h, 2h) predictions with 90% intervals.
4. **Model Comparison** — Chronological out-of-sample evaluation across Baseline and ML models.
5. **Peak Demand Alerts** — Statistical demand thresholds and upcoming spike detection.
6. **Uncertainty Analysis** — Prediction interval coverage, width, and residual behavior.
7. **Operational Insights** — Actionable decision-support recommendations for terminal & vessel readiness.
"""
)
