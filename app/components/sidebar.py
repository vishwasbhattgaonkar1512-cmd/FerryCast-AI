"""Shared data loaders and sidebar components for FerryCast-AI Streamlit app."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.features.feature_engineering import engineer_features
from src.forecasting.peak_detection import compute_demand_thresholds
from src.models.model_predictor import load_model_artifact

ROOT_DIR = Path(__file__).resolve().parents[2]


@st.cache_data(show_spinner="Loading cleaned ferry dataset...")
def load_cleaned_data() -> pd.DataFrame:
    path = ROOT_DIR / "data" / "processed" / "cleaned_dataset.csv"
    return pd.read_csv(path, parse_dates=["Timestamp"])


@st.cache_data(show_spinner="Preparing forecasting features...")
def load_featured_data() -> pd.DataFrame:
    df = load_cleaned_data()
    return engineer_features(df)


@st.cache_data
def load_evaluation_results() -> pd.DataFrame:
    path = ROOT_DIR / "models" / "evaluation_results" / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_uncertainty_results() -> pd.DataFrame:
    path = ROOT_DIR / "models" / "evaluation_results" / "uncertainty_summary.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_best_models() -> dict:
    path = ROOT_DIR / "models" / "evaluation_results" / "best_models.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_resource(show_spinner="Loading forecasting model...")
def get_cached_model_artifact(model_name: str, target_col: str, horizon: str) -> dict:
    return load_model_artifact(model_name, target_col, horizon)


@st.cache_data
def get_cached_thresholds(target_col: str) -> dict:
    df = load_cleaned_data()
    obs = df.loc[df["is_observed"] == 1, target_col]
    return compute_demand_thresholds(obs)


def render_sidebar_brand():
    with st.sidebar:
        st.markdown("## ⛴️ FerryCast-AI")
        st.caption("Toronto Island Ferry Demand Forecasting & Decision Support")
        st.divider()
