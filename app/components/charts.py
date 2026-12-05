"""Reusable Plotly chart builders for FerryCast-AI."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_historical_series(df: pd.DataFrame, title: str = "Historical Ferry Ticket Demand") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Timestamp"], y=df["Sales Count"], name="Sales Count", mode="lines", line=dict(width=1.5)))
    fig.add_trace(go.Scatter(x=df["Timestamp"], y=df["Redemption Count"], name="Redemption Count", mode="lines", line=dict(width=1.5)))
    fig.update_layout(title=title, xaxis_title="Timestamp", yaxis_title="Ticket Count", template="plotly_white", height=400)
    return fig


def plot_forecast_with_interval(
    history_df: pd.DataFrame,
    target_col: str,
    target_ts: pd.Timestamp,
    pred: float,
    lower: float,
    upper: float,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history_df["Timestamp"],
            y=history_df[target_col],
            name="Recent Observed/Cleaned",
            mode="lines+markers",
            marker=dict(size=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[target_ts],
            y=[pred],
            name="Forecast",
            mode="markers",
            marker=dict(size=12, color="#dc2626", symbol="diamond"),
            error_y=dict(
                type="data",
                symmetric=False,
                array=[upper - pred],
                arrayminus=[pred - lower],
                color="#dc2626",
                thickness=2,
                width=6,
            ),
        )
    )
    fig.update_layout(
        title=f"{target_col} — Forecast at {target_ts}",
        xaxis_title="Timestamp",
        yaxis_title="Tickets",
        template="plotly_white",
        height=420,
    )
    return fig
