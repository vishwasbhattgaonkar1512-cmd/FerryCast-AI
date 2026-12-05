"""Reusable KPI card helpers for FerryCast-AI."""

import streamlit as st


def render_demand_badge(level: str, color: str, description: str):
    st.markdown(
        f"""
        <div style="padding: 12px 16px; border-radius: 8px; border-left: 6px solid {color}; background-color: rgba(128,128,128,0.08);">
            <strong style="color: {color}; font-size: 1.05rem;">{level}</strong><br/>
            <span style="font-size: 0.9rem;">{description}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
