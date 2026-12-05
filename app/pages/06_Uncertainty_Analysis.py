"""Page 6: Uncertainty Analysis."""

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.sidebar import load_uncertainty_results, render_sidebar_brand

st.set_page_config(page_title="Uncertainty Analysis | FerryCast-AI", page_icon="📐", layout="wide")
render_sidebar_brand()

st.title("📐 Forecast Uncertainty Analysis")
st.caption(
    "90% prediction intervals calibrated using 2024 out-of-sample residuals and evaluated on 2025 test data. "
    "Note: Residual quantiles (q_low) can be negative when predictions exceed actuals; final ticket-count bounds "
    "are clipped at ≥ 0. A 90% prediction interval is an empirical historical error bound, not a guarantee."
)

unc_df = load_uncertainty_results()
if unc_df.empty:
    st.warning("Uncertainty results not found. Run `python -m src.models.model_trainer` first.")
else:
    target_filter = st.selectbox("Select Target", unc_df["Target"].unique().tolist())
    sub = unc_df[unc_df["Target"] == target_filter]
    st.dataframe(sub, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig_cov = px.bar(sub, x="Horizon", y="Empirical_Coverage_pct", color="Model", barmode="group", title="Empirical 90% Interval Coverage (%)")
        fig_cov.add_hline(y=90.0, line_dash="dash", line_color="red")
        st.plotly_chart(fig_cov, width="stretch")
    with c2:
        fig_w = px.bar(sub, x="Horizon", y="Mean_Interval_Width", color="Model", barmode="group", title="Mean 90% Interval Width (Tickets)")
        st.plotly_chart(fig_w, width="stretch")
