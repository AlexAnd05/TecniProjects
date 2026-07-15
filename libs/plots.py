"""Plotly chart helpers for the Report Analysis app."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


COMMON_HOVER_COLUMNS = ["Event", "Area", "SessionFolder", "Driver", "Run", "Lap", "LapType", "LapMarker", "LapTime_raw", "Tire", "SourceFile"]


def _parse_time_to_seconds(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    if not text:
        return None
    try:
        if ":" not in text:
            return float(text)
        parts = [float(part) for part in text.split(":")]
        if len(parts) == 2:
            minutes, seconds = parts
            return minutes * 60 + seconds
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return hours * 3600 + minutes * 60 + seconds
    except ValueError:
        return None
    return None


def _coerce_plot_series(series: pd.Series, prefer_time: bool = False) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series

    valid_original = series.notna().sum()
    if not valid_original:
        return series

    if prefer_time:
        converted_time = series.map(_parse_time_to_seconds)
        if converted_time.notna().sum() / valid_original >= 0.65:
            return converted_time

    converted = pd.to_numeric(series.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")
    if converted.notna().sum() / valid_original >= 0.65:
        return converted
    return series


def _axis_sort_series(series: pd.Series, column_name: str) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series

    valid_original = series.notna().sum()
    if not valid_original:
        return series

    lower_name = column_name.lower()
    if "time" in lower_name or "start" in lower_name:
        converted_time = series.map(_parse_time_to_seconds)
        if converted_time.notna().sum() / valid_original >= 0.65:
            return converted_time

    converted = pd.to_numeric(series.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")
    if converted.notna().sum() / valid_original >= 0.65:
        return converted
    return series.astype(str)


def _ordered_categories(working: pd.DataFrame, x: str) -> dict[str, list] | None:
    if pd.api.types.is_numeric_dtype(working[x]):
        return None
    ordered = (
        working[[x, "__SortX"]]
        .drop_duplicates(subset=[x])
        .sort_values("__SortX", kind="mergesort")[x]
        .tolist()
    )
    return {x: ordered} if ordered else None


def _line_group_columns(working: pd.DataFrame, x: str, y_cols: list[str], color_col: str | None, symbol_col: str | None) -> list[str]:
    candidates = [color_col, symbol_col, "SessionFolder", "RunLabel", "Run", "SourceFile"]
    group_cols: list[str] = []
    for col in candidates:
        if col and col in working.columns and col != x and col not in y_cols and col not in group_cols:
            group_cols.append(col)
    return group_cols


def _prepare_line_order(
    working: pd.DataFrame,
    x: str,
    y_cols: list[str],
    color_col: str | None,
    symbol_col: str | None,
) -> tuple[pd.DataFrame, str | None, dict[str, list] | None]:
    working = working.copy()
    working["__SortX"] = _axis_sort_series(working[x], x)
    group_cols = _line_group_columns(working, x, y_cols, color_col, symbol_col)
    sort_cols = group_cols + ["__SortX"]
    if "Lap" in working.columns and "Lap" not in sort_cols and x != "Lap":
        sort_cols.append("Lap")
    working = working.sort_values(sort_cols, kind="mergesort")

    line_group_col = None
    if group_cols:
        line_group_col = "__LineGroup"
        working[line_group_col] = working[group_cols].fillna("").astype(str).agg(" | ".join, axis=1)

    return working, line_group_col, _ordered_categories(working, x)


def empty_figure(message: str = "No data available") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, showarrow=False, font=dict(size=16))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=420, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def lap_time_evolution(df: pd.DataFrame, title: str = "Lap time evolution") -> go.Figure:
    if df.empty or "LapTime_s" not in df.columns:
        return empty_figure("No lap time data available")
    working = df.dropna(subset=["LapTime_s"]).copy()
    if working.empty:
        return empty_figure("No valid lap times")
    x_col = "Lap" if "Lap" in working.columns else "StartTime"
    hover_cols = [c for c in ["SessionFolder", "Driver", "LapMarker", "Run", "LapTime_raw", "Tire", "SourceFile"] if c in working.columns]
    fig = px.scatter(
        working,
        x=x_col,
        y="LapTime_s",
        color="Driver" if "Driver" in working.columns else None,
        symbol="SessionFolder" if "SessionFolder" in working.columns else None,
        hover_data=hover_cols,
        title=title,
    )
    fig.update_traces(mode="markers+lines")
    fig.update_yaxes(title="Lap time [s]", autorange="reversed")
    fig.update_layout(height=520, legend_title_text="Driver / Session")
    return fig


def metric_vs_lap(df: pd.DataFrame, metric: str, title: str | None = None) -> go.Figure:
    if df.empty or metric not in df.columns:
        return empty_figure(f"Metric not available: {metric}")
    working = df.dropna(subset=[metric]).copy()
    if working.empty:
        return empty_figure(f"No valid values for {metric}")
    x_col = "Lap" if "Lap" in working.columns else "StartTime"
    hover_cols = [c for c in ["SessionFolder", "Driver", "LapMarker", "Run", "LapTime_raw", "Tire", "SourceFile"] if c in working.columns]
    fig = px.scatter(
        working,
        x=x_col,
        y=metric,
        color="Driver" if "Driver" in working.columns else None,
        symbol="SessionFolder" if "SessionFolder" in working.columns else None,
        hover_data=hover_cols,
        title=title or f"{metric} vs {x_col}",
    )
    fig.update_traces(mode="markers+lines")
    fig.update_layout(height=520)
    return fig


def metric_box(df: pd.DataFrame, metric: str, title: str | None = None) -> go.Figure:
    if df.empty or metric not in df.columns:
        return empty_figure(f"Metric not available: {metric}")
    working = df.dropna(subset=[metric]).copy()
    if working.empty:
        return empty_figure(f"No valid values for {metric}")
    x_col = "Driver" if "Driver" in working.columns else "SessionFolder"
    color_col = "SessionFolder" if "SessionFolder" in working.columns else None
    fig = px.box(working, x=x_col, y=metric, color=color_col, points="all", title=title or f"{metric} distribution")
    fig.update_layout(height=500)
    return fig


def custom_xy_chart(
    df: pd.DataFrame,
    x: str,
    y_cols: list[str],
    chart_type: str = "scatter",
    color_col: str | None = None,
    symbol_col: str | None = None,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    y_ref_lines: list[float] | None = None,
    title: str | None = None,
) -> go.Figure:
    """Build a configurable chart from selected X/Y columns."""
    y_cols = [col for col in y_cols if col in df.columns]
    if df.empty or x not in df.columns or not y_cols:
        return empty_figure("Select valid X and Y columns")

    chart_type = chart_type.lower()
    hover_cols = [c for c in COMMON_HOVER_COLUMNS if c in df.columns and c != x and c not in y_cols]
    if color_col == "None":
        color_col = None
    if symbol_col == "None":
        symbol_col = None
    color_col = color_col if color_col in df.columns else None
    symbol_col = symbol_col if symbol_col in df.columns else None

    base_cols = [x] + y_cols + hover_cols
    for col in [color_col, symbol_col]:
        if col and col not in base_cols:
            base_cols.append(col)

    working = df[base_cols].copy()
    working[x] = _coerce_plot_series(working[x], prefer_time="laptime" in x.lower())
    for y_col in y_cols:
        working[y_col] = _coerce_plot_series(working[y_col], prefer_time="laptime" in y_col.lower())
    working = working.dropna(subset=[x] + y_cols, how="any")
    if working.empty:
        return empty_figure("No valid rows for this chart")

    category_orders = None
    line_group_col = None
    if chart_type == "line":
        working, line_group_col, category_orders = _prepare_line_order(working, x, y_cols, color_col, symbol_col)

    if len(y_cols) == 1:
        y = y_cols[0]
        if chart_type == "line":
            fig = px.line(
                working,
                x=x,
                y=y,
                color=color_col,
                line_group=line_group_col,
                hover_data=hover_cols,
                category_orders=category_orders,
                title=title or f"{y} vs {x}",
            )
            fig.update_traces(mode="lines+markers")
        elif chart_type == "box":
            fig = px.box(working, x=x, y=y, color=color_col, points="all", hover_data=hover_cols, title=title or f"{y} by {x}")
        else:
            fig = px.scatter(
                working,
                x=x,
                y=y,
                color=color_col,
                symbol=symbol_col,
                hover_data=hover_cols,
                title=title or f"{y} vs {x}",
            )
            fig.update_traces(mode="markers")
    else:
        id_cols = []
        for col in [x, color_col, symbol_col] + hover_cols:
            if col and col in working.columns and col not in id_cols:
                id_cols.append(col)
        if line_group_col and line_group_col not in id_cols:
            id_cols.append(line_group_col)
        long_df = working[id_cols + y_cols].melt(
            id_vars=id_cols,
            value_vars=y_cols,
            var_name="Metric",
            value_name="Value",
        ).dropna(subset=["Value"])
        if long_df.empty:
            return empty_figure("No valid values for selected Y columns")

        if chart_type == "line":
            long_line_group = None
            if line_group_col:
                long_line_group = "__MetricLineGroup"
                long_df[long_line_group] = long_df[line_group_col].astype(str) + " | " + long_df["Metric"].astype(str)
            fig = px.line(
                long_df,
                x=x,
                y="Value",
                color="Metric",
                line_group=long_line_group,
                hover_data=hover_cols,
                category_orders=category_orders,
                title=title or "Custom metrics vs X",
            )
            fig.update_traces(mode="lines+markers")
        elif chart_type == "box":
            fig = px.box(long_df, x=x, y="Value", color="Metric", points="all", hover_data=hover_cols, title=title or "Custom metric distribution")
        else:
            fig = px.scatter(
                long_df,
                x=x,
                y="Value",
                color="Metric",
                symbol=symbol_col,
                hover_data=hover_cols,
                title=title or "Custom metrics vs X",
            )
            fig.update_traces(mode="markers")

    if x_range is not None:
        fig.update_xaxes(range=list(x_range))
    if y_range is not None:
        fig.update_yaxes(range=list(y_range))
    for y_ref in y_ref_lines or []:
        fig.add_hline(y=y_ref, line_color="red", line_dash="dash", line_width=2)
    fig.update_layout(height=560)
    return fig


def scatter_xy(df: pd.DataFrame, x: str, y: str, title: str | None = None) -> go.Figure:
    if df.empty or x not in df.columns or y not in df.columns:
        return empty_figure("Selected X/Y metric is not available")
    working = df.dropna(subset=[x, y]).copy()
    if working.empty:
        return empty_figure("No valid X/Y data")
    hover_cols = [c for c in ["SessionFolder", "Driver", "Lap", "LapMarker", "Run", "LapTime_raw", "SourceFile"] if c in working.columns]
    fig = px.scatter(
        working,
        x=x,
        y=y,
        color="Driver" if "Driver" in working.columns else None,
        symbol="SessionFolder" if "SessionFolder" in working.columns else None,
        hover_data=hover_cols,
        title=title or f"{y} vs {x}",
    )
    fig.update_layout(height=520)
    return fig


def heatmap_metric_by_driver_session(df: pd.DataFrame, metric: str, agg: str = "mean") -> go.Figure:
    if df.empty or metric not in df.columns or "Driver" not in df.columns or "SessionFolder" not in df.columns:
        return empty_figure("Heatmap requires Driver, SessionFolder and selected metric")
    working = df.dropna(subset=[metric]).copy()
    if working.empty:
        return empty_figure(f"No valid values for {metric}")
    pivot = working.pivot_table(index="Driver", columns="SessionFolder", values=metric, aggfunc=agg)
    if pivot.empty:
        return empty_figure("No pivot data available")
    fig = px.imshow(pivot, text_auto=".2f", aspect="auto", title=f"{metric} by driver/session ({agg})")
    fig.update_layout(height=520)
    return fig


def multi_metric_vs_lap(df: pd.DataFrame, metrics: list[str], title: str | None = None, x_col: str = "Lap") -> go.Figure:
    """Plot several metric columns against lap/start time using a long-form melt."""
    metrics = [m for m in metrics if m in df.columns]
    if df.empty or not metrics:
        return empty_figure("No preset channels available")
    x_col = x_col if x_col in df.columns else ("Lap" if "Lap" in df.columns else "StartTime")
    id_cols = [c for c in [x_col, "Driver", "SessionFolder", "LapMarker", "Run", "LapTime_raw", "SourceFile"] if c in df.columns]
    working = df[id_cols + metrics].copy().melt(
        id_vars=id_cols,
        value_vars=metrics,
        var_name="Metric",
        value_name="Value",
    ).dropna(subset=["Value"])
    if working.empty:
        return empty_figure("No valid values for preset channels")
    fig = px.scatter(
        working,
        x=x_col,
        y="Value",
        color="Driver" if "Driver" in working.columns else "Metric",
        symbol="Metric",
        line_group="Metric" if "Driver" not in working.columns else None,
        hover_data=[c for c in ["SessionFolder", "Driver", "Metric", "LapMarker", "Run", "LapTime_raw", "SourceFile"] if c in working.columns],
        title=title or "Preset metrics vs lap",
    )
    fig.update_traces(mode="markers+lines")
    fig.update_layout(height=520, legend_title_text="Driver / Metric")
    return fig


def multi_metric_box(df: pd.DataFrame, metrics: list[str], title: str | None = None) -> go.Figure:
    metrics = [m for m in metrics if m in df.columns]
    if df.empty or not metrics:
        return empty_figure("No preset channels available")
    id_cols = [c for c in ["Driver", "SessionFolder", "Lap", "LapMarker", "Run", "SourceFile"] if c in df.columns]
    working = df[id_cols + metrics].copy().melt(
        id_vars=id_cols,
        value_vars=metrics,
        var_name="Metric",
        value_name="Value",
    ).dropna(subset=["Value"])
    if working.empty:
        return empty_figure("No valid values for preset channels")
    x_col = "Driver" if "Driver" in working.columns else "Metric"
    fig = px.box(
        working,
        x=x_col,
        y="Value",
        color="Metric",
        points="all",
        title=title or "Preset metric distribution",
    )
    fig.update_layout(height=500)
    return fig
