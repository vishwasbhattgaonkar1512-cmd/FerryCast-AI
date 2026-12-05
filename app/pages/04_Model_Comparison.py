"""Page 4: Model Comparison."""

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.components.sidebar import load_best_models, load_evaluation_results, render_sidebar_brand

st.set_page_config(page_title="Model Comparison | FerryCast-AI", page_icon="⚖️", layout="wide")
render_sidebar_brand()

st.title("⚖️ Model Comparison")

eval_df = load_evaluation_results()
best_models = load_best_models()

if eval_df.empty:
    st.warning("Evaluation results not found. Run `python -m src.models.model_trainer` first.")
else:
    target_filter = st.selectbox("Select Target", eval_df["Target"].unique().tolist())
    sub = eval_df[eval_df["Target"] == target_filter]

    st.dataframe(sub, width="stretch")
    st.caption(
        "**Metric Notes:** Best models per horizon are selected by lowest **MAE**. "
        "**Forecast Accuracy (%)** is defined as `max(0, 100 - WAPE)`. "
        "Standard **MAPE** is sensitive to zero or near-zero actuals (small denominators inflate percentage errors), "
        "so **WAPE** and **sMAPE** are included for reliable comparison."
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_mae = px.bar(sub, x="Horizon", y="MAE", color="Model", barmode="group", title=f"{target_filter} — MAE by Horizon (Lead Time)")
        st.plotly_chart(fig_mae, width="stretch")
    with c2:
        fig_rmse = px.bar(sub, x="Horizon", y="RMSE", color="Model", barmode="group", title=f"{target_filter} — RMSE by Horizon (Lead Time)")
        st.plotly_chart(fig_rmse, width="stretch")

    st.subheader("Error Drift Across Forecast Lead Time (H1: 15m → H4: 120m)")
    h1_df = sub[sub["Horizon"] == "H1"][["Model", "MAE"]].rename(columns={"MAE": "MAE_H1_15m"})
    h4_df = sub[sub["Horizon"] == "H4"][["Model", "MAE"]].rename(columns={"MAE": "MAE_H4_120m"})
    drift_df = h1_df.merge(h4_df, on="Model")
    drift_df["Error_Drift_MAE"] = (drift_df["MAE_H4_120m"] - drift_df["MAE_H1_15m"]).round(2)
    drift_df["Drift_Pct"] = ((drift_df["Error_Drift_MAE"] / drift_df["MAE_H1_15m"]) * 100).round(1)
    st.dataframe(drift_df, width="stretch")

    stat_path = Path(__file__).resolve().parents[2] / "models" / "evaluation_results" / "statistical_comparison.csv"
    if stat_path.exists():
        import pandas as pd
        st.divider()
        st.subheader("Statistical Models (ARIMA / SARIMA — Separate Evaluation Window)")
        st.caption(
            "Note: ARIMA and SARIMA were evaluated on a 14-day train / 7-day January 2025 test window "
            "and must not be directly ranked against the full-year 2025 ML evaluation above."
        )
        stat_df = pd.read_csv(stat_path)
        st.dataframe(stat_df[stat_df["Target"] == target_filter], width="stretch")
