"""Plotly chart helpers for automatic EDA."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


MAX_CHART_ROWS = 50_000
MAX_HEATMAP_ROWS = 1_000
MAX_CATEGORIES = 20

CHART_HEIGHT = 360
BIVARIATE_HEIGHT = 420
EMPTY_HEIGHT = 320
DEFAULT_MARGIN = {"l": 30, "r": 30, "t": 50, "b": 30}

PALETTE = {
    "primary": "#2563eb",
    "secondary": "#f97316",
    "categorical": "#14b8a6",
    "datetime": "#8b5cf6",
    "trend": "#ef4444",
    "line": "#0f766e",
    "empty_text": "#64748b",
    "missing_low": "#f8fafc",
    "missing_high": "#ef4444",
}

CORRELATION_COLORSCALE = "RdBu"


def univariate_chart(df: pd.DataFrame, column: str, column_type: str) -> go.Figure:
    """Return an automatic single-column chart based on semantic type."""

    if column_type == "numeric":
        return numeric_univariate(df, column)
    if column_type == "categorical":
        return categorical_univariate(df, column)
    if column_type == "datetime":
        return datetime_univariate(df, column)
    return _empty_figure(f"No univariate chart for {column_type} columns")


def numeric_univariate(df: pd.DataFrame, column: str) -> go.Figure:
    data = pd.to_numeric(_sample_df(df)[column], errors="coerce").dropna()
    if data.empty:
        return _empty_figure("No numeric values")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.06,
    )
    fig.add_trace(go.Histogram(x=data, nbinsx=40, marker_color=PALETTE["primary"], name="Count"), row=1, col=1)
    fig.add_trace(
        go.Box(x=data, marker_color=PALETTE["secondary"], boxpoints=False, name="Distribution"),
        row=2,
        col=1,
    )
    fig.update_layout(title=str(column), showlegend=False, bargap=0.04, height=CHART_HEIGHT)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    return fig


def categorical_univariate(df: pd.DataFrame, column: str) -> go.Figure:
    values = _sample_df(df)[column].dropna().astype("string")
    counts = values.value_counts().head(MAX_CATEGORIES).sort_values(ascending=True)
    if counts.empty:
        return _empty_figure("No categorical values")

    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index.astype(str),
            orientation="h",
            marker_color=PALETTE["categorical"],
        )
    )
    fig.update_layout(title=str(column), xaxis_title="Count", yaxis_title="", height=CHART_HEIGHT)
    return fig


def datetime_univariate(df: pd.DataFrame, column: str) -> go.Figure:
    dates = pd.to_datetime(_sample_df(df)[column], errors="coerce").dropna()
    if dates.empty:
        return _empty_figure("No datetime values")

    counts = pd.Series(1, index=dates).resample(_time_bucket(dates)).sum()
    fig = go.Figure(go.Scatter(x=counts.index, y=counts.values, mode="lines+markers", line_color=PALETTE["datetime"]))
    fig.update_layout(title=str(column), xaxis_title="Time", yaxis_title="Count", height=CHART_HEIGHT)
    return fig


def missing_heatmap(df: pd.DataFrame) -> go.Figure:
    data = df.head(MAX_HEATMAP_ROWS).isna().astype(int)
    if data.empty:
        return _empty_figure("No rows to inspect")

    fig = go.Figure(
        go.Heatmap(
            z=data.T.values,
            x=list(range(len(data))),
            y=[str(col) for col in data.columns],
            colorscale=[[0, PALETTE["missing_low"]], [1, PALETTE["missing_high"]]],
            showscale=True,
            colorbar={"title": "Missing"},
        )
    )
    fig.update_layout(
        title="Missing Value Pattern",
        xaxis_title="Row index",
        yaxis_title="Column",
        height=max(320, min(900, 26 * max(len(data.columns), 1))),
    )
    return fig


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return _empty_figure("At least two numeric columns are required")

    corr = numeric_df.corr(numeric_only=True)
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=[str(col) for col in corr.columns],
            y=[str(col) for col in corr.index],
            zmin=-1,
            zmax=1,
            colorscale=CORRELATION_COLORSCALE,
            reversescale=True,
            colorbar={"title": "r"},
        )
    )
    fig.update_layout(title="Numeric Correlation", height=max(420, min(900, 34 * len(corr.columns))))
    return fig


def feature_vs_target(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
    feature_type: str,
    target_type: str,
) -> go.Figure:
    """Return a bivariate chart for a feature and selected target."""

    sampled = _sample_df(df)
    if feature_col == target_col:
        data = pd.DataFrame(
            {
                feature_col: sampled[feature_col],
                "__target__": sampled[target_col],
            }
        ).dropna()
        target_data_col = "__target__"
    else:
        data = sampled[[feature_col, target_col]].dropna()
        target_data_col = target_col

    if data.empty:
        return _empty_figure("No complete values")

    if feature_type == "numeric" and target_type == "numeric":
        return _numeric_numeric(data, feature_col, target_data_col, target_col)
    if feature_type == "categorical" and target_type == "numeric":
        return _categorical_numeric(data, feature_col, target_data_col, target_col)
    if feature_type == "numeric" and target_type == "categorical":
        return _numeric_categorical(data, feature_col, target_data_col, target_col)
    if feature_type == "categorical" and target_type == "categorical":
        return _categorical_categorical(data, feature_col, target_data_col, target_col)
    if feature_type == "datetime" and target_type == "numeric":
        return _datetime_numeric(data, feature_col, target_data_col, target_col)

    return _empty_figure(f"No chart for {feature_type} x {target_type}")


def _numeric_numeric(data: pd.DataFrame, feature_col: str, target_col: str, target_label: str) -> go.Figure:
    x = pd.to_numeric(data[feature_col], errors="coerce")
    y = pd.to_numeric(data[target_col], errors="coerce")
    clean = pd.DataFrame({"x": x, "y": y}).dropna()
    if clean.empty:
        return _empty_figure("No numeric pairs")

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=clean["x"],
            y=clean["y"],
            mode="markers",
            marker={"color": PALETTE["primary"], "opacity": 0.55, "size": 6},
            name="Rows",
        )
    )

    if len(clean) >= 2 and clean["x"].nunique() >= 2:
        coeff = np.polyfit(clean["x"], clean["y"], deg=1)
        x_line = np.linspace(clean["x"].min(), clean["x"].max(), 100)
        y_line = coeff[0] * x_line + coeff[1]
        fig.add_trace(go.Scatter(x=x_line, y=y_line, mode="lines", line_color=PALETTE["trend"], name="Trend"))

    fig.update_layout(title=f"{feature_col} vs {target_label}", xaxis_title=str(feature_col), yaxis_title=str(target_label), height=BIVARIATE_HEIGHT)
    return fig


def _categorical_numeric(data: pd.DataFrame, feature_col: str, target_col: str, target_label: str) -> go.Figure:
    top = _top_categories(data[feature_col])
    data = data[data[feature_col].astype("string").isin(top)]
    fig = go.Figure()
    for category in top:
        values = pd.to_numeric(data.loc[data[feature_col].astype("string") == category, target_col], errors="coerce").dropna()
        if not values.empty:
            fig.add_trace(go.Box(y=values, name=str(category), boxpoints="outliers"))
    fig.update_layout(title=f"{feature_col} vs {target_label}", xaxis_title=str(feature_col), yaxis_title=str(target_label), height=BIVARIATE_HEIGHT)
    return fig if fig.data else _empty_figure("No grouped numeric values")


def _numeric_categorical(data: pd.DataFrame, feature_col: str, target_col: str, target_label: str) -> go.Figure:
    top = _top_categories(data[target_col])
    fig = go.Figure()
    for category in top:
        values = pd.to_numeric(data.loc[data[target_col].astype("string") == category, feature_col], errors="coerce").dropna()
        if not values.empty:
            fig.add_trace(go.Histogram(x=values, name=str(category), opacity=0.62, nbinsx=35))
    fig.update_layout(
        title=f"{feature_col} by {target_label}",
        xaxis_title=str(feature_col),
        yaxis_title="Count",
        barmode="overlay",
        height=BIVARIATE_HEIGHT,
    )
    return fig if fig.data else _empty_figure("No class distributions")


def _categorical_categorical(data: pd.DataFrame, feature_col: str, target_col: str, target_label: str) -> go.Figure:
    feature_top = _top_categories(data[feature_col])
    target_top = _top_categories(data[target_col])
    data = data[
        data[feature_col].astype("string").isin(feature_top)
        & data[target_col].astype("string").isin(target_top)
    ]
    table = pd.crosstab(data[feature_col].astype("string"), data[target_col].astype("string"), normalize="index")
    if table.empty:
        return _empty_figure("No category pairs")

    fig = go.Figure()
    for target_value in table.columns:
        fig.add_trace(go.Bar(x=table.index.astype(str), y=table[target_value], name=str(target_value)))
    fig.update_layout(
        title=f"{feature_col} vs {target_label}",
        xaxis_title=str(feature_col),
        yaxis_title="Share",
        barmode="stack",
        height=BIVARIATE_HEIGHT,
    )
    return fig


def _datetime_numeric(data: pd.DataFrame, feature_col: str, target_col: str, target_label: str) -> go.Figure:
    dates = pd.to_datetime(data[feature_col], errors="coerce")
    values = pd.to_numeric(data[target_col], errors="coerce")
    clean = pd.DataFrame({"date": dates, "value": values}).dropna()
    if clean.empty:
        return _empty_figure("No datetime numeric pairs")

    bucket = _time_bucket(clean["date"])
    grouped = clean.set_index("date")["value"].resample(bucket).mean().dropna()
    fig = go.Figure(go.Scatter(x=grouped.index, y=grouped.values, mode="lines+markers", line_color=PALETTE["line"]))
    fig.update_layout(title=f"{feature_col} vs {target_label}", xaxis_title=str(feature_col), yaxis_title=f"Mean {target_label}", height=BIVARIATE_HEIGHT)
    return fig


def _sample_df(df: pd.DataFrame, limit: int = MAX_CHART_ROWS) -> pd.DataFrame:
    if len(df) > limit:
        return df.sample(n=limit, random_state=42)
    return df


def _top_categories(series: pd.Series, limit: int = MAX_CATEGORIES) -> list[str]:
    return series.dropna().astype("string").value_counts().head(limit).index.astype(str).tolist()


def _time_bucket(series: pd.Series) -> str:
    span = series.max() - series.min()
    days = max(span.days, 0)
    if days <= 2:
        return "h"
    if days <= 120:
        return "D"
    if days <= 900:
        return "W"
    return "ME"


def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 14, "color": PALETTE["empty_text"]},
    )
    fig.update_layout(
        xaxis={"visible": False},
        yaxis={"visible": False},
        height=EMPTY_HEIGHT,
        margin=DEFAULT_MARGIN,
    )
    return fig
