from __future__ import annotations

from io import BytesIO
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from libs.KPI_builder import build_best_lap_table, build_session_summary, build_system_check_table
from libs.io_utils import (
    REPORT_AREAS,
    combine_loaded_reports,
    event_root_from_library_selection,
    extract_zip_to_temp,
    find_event_root,
    is_event_root,
    list_child_dirs,
    list_available_areas,
    list_available_sessions,
    list_report_library_categories,
    list_report_library_events,
    list_report_library_years,
    load_event_reports,
    numeric_columns,
)
from libs.timing_context import build_own_timing_context, load_timing_context, save_timing_context
from libs.timing_enrichment import TimingEnrichmentSummary, enrich_wintax_with_timing_context
from libs.plots import (
    custom_xy_chart,
    heatmap_metric_by_driver_session,
    lap_time_evolution,
    metric_box,
    metric_vs_lap,
    multi_metric_box,
    multi_metric_vs_lap,
    scatter_xy,
)

from libs.preset_utils import (
    load_preset,
    missing_channels,
    preset_channel_audit,
    preset_path_for_area,
    resolve_channel,
    resolve_channels,
)

st.set_page_config(page_title="WinTAX Report Analysis", layout="wide")

LOAD_CACHE_VERSION = 3
FILTER_STATE_VERSION = 3
APP_ROOT = Path(__file__).resolve().parent
LAYOUT_DIR = APP_ROOT / "layouts"
PERSISTED_MULTISELECT_KEYS = [
    "load_sessions",
    "filter_sessions",
    "filter_drivers",
    "filter_runs",
    "filter_lap_types",
    "filter_lap_markers",
]
REPORT_EXPORT_WIDTH = 1800
REPORT_EXPORT_CHART_ASPECT = 0.675
REPORT_EXPORT_BG = "#0e1117"
REPORT_EXPORT_GRID_COLOR = "#2b313d"
REPORT_EXPORT_COLORWAY = ["#7cc7ff", "#0085ff", "#f4a3a3", "#ff3030", "#2ad39f", "#f8b84e", "#c084fc"]
DEFAULT_TIMING_CONTEXT_PATH = APP_ROOT / "timing_context" / "own_timing_context.csv"
DRIVER_METRIC_COLUMN_RE = re.compile(r"^T(?P<turn>\d{1,2})_(?P<rest>.+)$")
DRIVER_METRIC_STATS = {"Avg", "Average", "Max", "Min", "Median", "Sum", "Count", "Std"}
DRIVER_METRIC_PHASE_ORDER = ["Entry", "Mid", "Exit", "Other"]
DRIVER_METRICS_TURN_KEY_PREFIX = "driver_metrics_turn_dashboard"



def pick_defaults(available: list[str], desired: list[str], limit: int = 6) -> list[str]:
    selected = [m for m in desired if m in available]
    if selected:
        return selected[:limit]
    return available[: min(limit, len(available))]

def dataframe_download_button(df: pd.DataFrame, filename: str, label: str = "Download CSV") -> None:
    if df.empty:
        return
    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
    )

def default_reports_library_path() -> str:
    return ""

def selectbox_with_previous(label: str, options: list[str], key: str, **kwargs):
    if not options:
        return None
    store_key = f"{key}_stored"
    widget_key = f"{key}_widget"
    if widget_key in st.session_state:
        previous = st.session_state[widget_key]
    elif store_key in st.session_state:
        previous = st.session_state[store_key]
    else:
        previous = st.session_state.get(key)
    if previous not in options:
        previous = options[0]
    st.session_state[store_key] = previous
    st.session_state[widget_key] = previous
    selected = st.selectbox(label, options, key=widget_key, **kwargs)
    st.session_state[store_key] = selected
    return selected

def resolve_library_event_root(library_root: Path) -> Path | None:
    years = list_report_library_years(library_root)
    if not years:
        st.warning("No year folders found in this path.")
        return None

    year = selectbox_with_previous("Year", years, key="selected_year")
    if not year:
        return None

    categories = list_report_library_categories(library_root, year)
    if not categories:
        st.warning(f"No category folders found in {year}.")
        return None

    category = selectbox_with_previous("Category", categories, key="selected_category")
    if not category:
        return None

    events = list_report_library_events(library_root, year, category)
    if not events:
        st.warning(f"No event folders found in {year}/{category}.")
        return None

    event = selectbox_with_previous("Event", events, key="selected_event")
    if not event:
        return None

    event_root = event_root_from_library_selection(library_root, year, category, event)
    if not is_event_root(event_root):
        st.error(f"Selected event does not contain a valid Reports folder: {event_root}")
        return None

    st.success(f"Event selected: {year} / {category} / {event}")
    return event_root

def resolve_input_event_root():
    st.subheader("Event selection")
    uploaded = st.file_uploader("Upload event ZIP", type=["zip"])
    path_text = st.text_input(
        "Reports library or event folder path",
        value=st.session_state.get("reports_path", default_reports_library_path()),
        help="Use the root Reports folder to select year/category/event, or paste an event folder directly.",
    )
    st.session_state["reports_path"] = path_text

    event_root = None
    if uploaded is not None:
        try:
            event_root = extract_zip_to_temp(uploaded)
            st.success(f"ZIP loaded: {event_root.name}")
        except Exception as exc:
            st.error(f"Could not extract ZIP: {exc}")
    elif path_text.strip():
        try:
            selected_path = Path(path_text.strip()).expanduser()
            if is_event_root(selected_path) or (selected_path.name.lower() == "reports" and any((selected_path / area).is_dir() for area in REPORT_AREAS)):
                event_root = find_event_root(selected_path)
                st.success(f"Event folder found: {event_root.name}")
            else:
                event_root = resolve_library_event_root(selected_path)
        except Exception as exc:
            st.error(str(exc))
    return event_root

def load_data_ui(event_root: Path):
    available_sessions = list_available_sessions(event_root)

    st.subheader("Load selection")
    sessions = _stable_empty_default_multiselect("Sessions", available_sessions, "load_sessions")
    st.caption("No session selected means all sessions are loaded. Report areas are always loaded: Performance, Systems, Warm Up and Driver Metrics.")

    load_clicked = st.button("Load reports", type="primary", use_container_width=True)
    cache_key = f"{LOAD_CACHE_VERSION}|{event_root}|{REPORT_AREAS}|{sessions}"
    if load_clicked or st.session_state.get("load_cache_key") != cache_key:
        with st.spinner("Loading WinTAX reports..."):
            reports = load_event_reports(event_root, areas=REPORT_AREAS, sessions=sessions)
        st.session_state["reports"] = reports
        st.session_state["event_root"] = str(event_root)
        st.session_state["load_cache_key"] = cache_key

    return st.session_state.get("reports", {})

def initialise_empty_default_multiselects() -> None:
    if st.session_state.get("filter_state_version") == FILTER_STATE_VERSION:
        return
    for key in PERSISTED_MULTISELECT_KEYS:
        st.session_state[key] = []
        st.session_state[f"{key}_stored"] = []
    st.session_state["filter_state_version"] = FILTER_STATE_VERSION

def persistent_multiselect_value(key: str) -> list[str]:
    value = st.session_state.get(f"{key}_stored", st.session_state.get(key, []))
    return list(value or [])

def _stable_empty_default_multiselect(label: str, options: list[str], key: str, help_text: str | None = None) -> list[str]:
    store_key = f"{key}_stored"
    widget_key = f"{key}_widget"
    if widget_key in st.session_state:
        current = list(st.session_state.get(widget_key, []))
    elif store_key in st.session_state:
        current = list(st.session_state.get(store_key, []))
    elif key in st.session_state:
        current = list(st.session_state.get(key, []))
    else:
        current = []
    current = [value for value in current if value in options]
    st.session_state[store_key] = current
    st.session_state[widget_key] = current
    selected = st.multiselect(label, options, key=widget_key, help=help_text)
    selected = [value for value in selected if value in options]
    st.session_state[store_key] = selected
    return selected

def _filter_multiselect(label: str, options: list[str], key: str, help_text: str | None = None) -> list[str]:
    return _stable_empty_default_multiselect(label, options, key, help_text)

def render_global_filters(df: pd.DataFrame) -> None:
    if df.empty:
        return
    st.subheader("Global filters")

    if "SessionFolder" in df.columns:
        sessions = sorted(df["SessionFolder"].dropna().astype(str).unique())
        _filter_multiselect("Visible sessions", sessions, "filter_sessions")

    if "Driver" in df.columns:
        drivers = sorted(df["Driver"].dropna().astype(str).unique())
        _filter_multiselect("Drivers", drivers, "filter_drivers")

    if "RunLabel" in df.columns:
        runs = sorted(df["RunLabel"].dropna().astype(str).unique(), key=lambda x: (not x.replace(".", "", 1).isdigit(), x))
        _filter_multiselect("Run_Name", runs, "filter_runs", "Filter by WinTAX Run_Name.")

    if "LapType" in df.columns:
        preferred = ["Push", "Best Lap", "Warm Up", "Out", "Box"]
        available = sorted(df["LapType"].dropna().astype(str).unique())
        lap_types = [value for value in preferred if value in available] + [value for value in available if value not in preferred]
        _filter_multiselect("Lap type", lap_types, "filter_lap_types", "Push means laps without a WinTAX marker.")

    if "LapMarker" in df.columns:
        with st.expander("Raw LapMarker filter", expanded=False):
            markers = sorted([m for m in df["LapMarker"].fillna("").astype(str).unique() if m != ""])
            _filter_multiselect("LapMarker values", markers, "filter_lap_markers")

def apply_global_filters(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    filtered = df.copy()

    filter_specs = [
        ("SessionFolder", "filter_sessions"),
        ("Driver", "filter_drivers"),
        ("RunLabel", "filter_runs"),
        ("LapType", "filter_lap_types"),
    ]
    for column, key in filter_specs:
        selected = persistent_multiselect_value(key)
        if column in filtered.columns and selected is not None:
            selected = [str(value) for value in selected]
            if selected:
                filtered = filtered[filtered[column].astype(str).isin(selected)]

    selected_markers = persistent_multiselect_value("filter_lap_markers")
    if "LapMarker" in filtered.columns and selected_markers is not None:
        selected_markers = [str(value) for value in selected_markers]
        if selected_markers:
            filtered = filtered[
                filtered["LapMarker"].fillna("").astype(str).isin(selected_markers)
                | filtered["LapMarker"].fillna("").eq("")
            ]

    return filtered

def get_area_df(df: pd.DataFrame, area: str) -> pd.DataFrame:
    if df.empty or "Area" not in df.columns:
        return pd.DataFrame()
    area_df = df[df["Area"].eq(area)].copy()
    if area_df.empty:
        return area_df
    empty_columns = [col for col in area_df.columns if area_df[col].notna().sum() == 0]
    return area_df.drop(columns=empty_columns)

def render_missing_message(plot: dict[str, Any], df: pd.DataFrame) -> None:
    expected = []
    expected.extend(plot.get("y", []) or [])
    if plot.get("x") and plot.get("x") not in {"Lap", "LapTime_s", "StartTime"}:
        expected.append(plot.get("x"))
    missing = missing_channels(df, expected)
    if missing:
        with st.expander(f"Missing channels for: {plot.get('title', plot.get('type', 'plot'))}", expanded=False):
            st.code("\n".join(missing), language="text")

def render_preset_plot(df: pd.DataFrame, area: str, plot: dict[str, Any]) -> None:
    plot_type = str(plot.get("type", "line")).lower()
    title = plot.get("title")

    if plot_type == "best_laps":
        best = build_best_lap_table(df)
        st.markdown(f"##### {title or 'Best laps'}")
        if best.empty:
            st.info("No valid best-lap data available for current filters.")
        else:
            st.dataframe(best, use_container_width=True, hide_index=True)
            dataframe_download_button(best, f"{area.lower().replace(' ', '_')}_best_laps.csv", "Download best laps")
        return

    if plot_type == "lap_time":
        st.plotly_chart(lap_time_evolution(df, title or f"{area} - Lap time evolution"), use_container_width=True)
        return

    if plot_type == "data_check":
        metrics = resolve_channels(df, plot.get("y", []))
        if not metrics:
            render_missing_message(plot, df)
            return
        table = build_system_check_table(df, metrics)
        st.markdown(f"##### {title or 'Data check'}")
        if table.empty:
            st.info("No valid data-check values available for current filters.")
        else:
            st.dataframe(table, use_container_width=True, hide_index=True)
            dataframe_download_button(table, f"{area.lower().replace(' ', '_')}_data_check.csv", "Download data check")
        render_missing_message(plot, df)
        return

    if plot_type == "line":
        metrics = resolve_channels(df, plot.get("y", []))
        if metrics:
            x_col = plot.get("x", "Lap")
            st.plotly_chart(multi_metric_vs_lap(df, metrics, title, x_col=x_col), use_container_width=True)
        render_missing_message(plot, df)
        return

    if plot_type == "box":
        metrics = resolve_channels(df, plot.get("y", []))
        if metrics:
            st.plotly_chart(multi_metric_box(df, metrics, title), use_container_width=True)
        render_missing_message(plot, df)
        return

    if plot_type == "scatter":
        x_col = resolve_channel(df, plot.get("x")) if plot.get("x") else None
        y_cols = resolve_channels(df, plot.get("y", []))
        if x_col and y_cols:
            st.plotly_chart(scatter_xy(df, x_col, y_cols[0], title), use_container_width=True)
        render_missing_message(plot, df)
        return

    if plot_type == "heatmap":
        metrics = resolve_channels(df, plot.get("y", []))
        if metrics:
            st.plotly_chart(heatmap_metric_by_driver_session(df, metrics[0]), use_container_width=True)
        render_missing_message(plot, df)
        return

    st.warning(f"Unsupported preset plot type: {plot_type}")

def render_preset_dashboard(df: pd.DataFrame, area: str) -> bool:
    preset = load_preset(area)
    sections = preset.get("sections", [])
    if not sections:
        st.info(f"No preset file found for {area}. Expected: {preset_path_for_area(area)}")
        return False

    with st.expander("Preset channel audit", expanded=False):
        st.caption(f"Preset file: `{preset_path_for_area(area)}`")
        audit = preset_channel_audit(df, preset)
        if audit.empty:
            st.info("This preset does not declare channels.")
        else:
            st.dataframe(audit, use_container_width=True, hide_index=True)

    for section in sections:
        st.markdown(f"### {section.get('title', 'Preset section')}")
        if section.get("notes"):
            st.caption(section["notes"])
        for plot in section.get("plots", []):
            render_preset_plot(df, area, plot)
    return True

def ordered_columns(df: pd.DataFrame, preferred: list[str], include_numeric: bool = True) -> list[str]:
    columns = list(df.columns)
    ordered = [col for col in preferred if col in columns]
    if include_numeric:
        ordered.extend([col for col in plottable_numeric_columns(df) if col not in ordered])
    ordered.extend([col for col in columns if col not in ordered])
    return ordered

def is_plottable_numeric_column(series: pd.Series) -> bool:
    valid_original = series.notna().sum()
    if not valid_original:
        return False
    if pd.api.types.is_numeric_dtype(series):
        return True
    converted = pd.to_numeric(series.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")
    valid_converted = converted.notna().sum()
    return bool(valid_original and valid_converted / valid_original >= 0.65)

def plottable_numeric_columns(df: pd.DataFrame, exclude: list[str] | None = None) -> list[str]:
    exclude_set = set(exclude or [])
    skip = {
        "Area",
        "Driver",
        "DriverCode",
        "Event",
        "FileSession",
        "LapMarker",
        "LapType",
        "ReportType",
        "Run",
        "RunLabel",
        "SessionFolder",
        "SourceFile",
        "SourcePath",
        "StartTime",
        "Tire",
    }
    skip_prefixes = ("Run_Name", "Tire_")
    return [
        col
        for col in df.columns
        if col not in exclude_set
        and col not in skip
        and not any(col.startswith(prefix) for prefix in skip_prefixes)
        and not col.startswith("Meta_")
        and is_plottable_numeric_column(df[col])
    ]

def _plot_numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series
    return pd.to_numeric(series.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")

def _format_lap_value(value) -> str:
    if value is None or pd.isna(value):
        return ""
    try:
        numeric = float(value)
        if numeric.is_integer():
            return str(int(numeric))
    except (TypeError, ValueError):
        pass
    return str(value).strip()

def _driver_metric_phase(channel_metric: str) -> str:
    token = channel_metric.split("_", 1)[0]
    if token in {"Entry", "Mid", "Exit"}:
        return token
    if token.upper() == "BRK":
        return "Entry"
    return "Other"

def parse_driver_metric_column(column: str) -> dict[str, Any] | None:
    match = DRIVER_METRIC_COLUMN_RE.match(column)
    if not match:
        return None

    turn_number = int(match.group("turn"))
    rest = match.group("rest")
    channel_metric = rest
    stat = ""
    parts = rest.rsplit("_", 1)
    if len(parts) == 2 and parts[1].lower() in {value.lower() for value in DRIVER_METRIC_STATS}:
        channel_metric, stat = parts

    metric_key = f"{channel_metric}|{stat}"
    metric_label = f"{channel_metric} [{stat}]" if stat else channel_metric
    return {
        "Column": column,
        "TurnNumber": turn_number,
        "TurnLabel": f"T{turn_number:02d}",
        "Phase": _driver_metric_phase(channel_metric),
        "ChannelMetric": channel_metric,
        "Stat": stat,
        "MetricKey": metric_key,
        "MetricLabel": metric_label,
    }

def driver_metric_catalog(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in df.columns:
        parsed = parse_driver_metric_column(str(column))
        if parsed is None:
            continue
        parsed["NonNullCount"] = int(_plot_numeric_series(df[column]).notna().sum())
        rows.append(parsed)

    catalog = pd.DataFrame(rows)
    if catalog.empty:
        return catalog

    phase_rank = {phase: index for index, phase in enumerate(DRIVER_METRIC_PHASE_ORDER)}
    catalog["PhaseRank"] = catalog["Phase"].map(phase_rank).fillna(len(phase_rank)).astype(int)
    catalog["MetricSort"] = catalog["ChannelMetric"].str.lower() + "|" + catalog["Stat"].str.lower()
    return catalog.sort_values(["PhaseRank", "MetricSort", "TurnNumber"], kind="mergesort").reset_index(drop=True)

def _ordered_unique(values: pd.Series | list[str]) -> list[str]:
    return list(dict.fromkeys([str(value) for value in values]))

def _driver_metric_label_map(catalog: pd.DataFrame) -> dict[str, str]:
    if catalog.empty:
        return {}
    labels = catalog.drop_duplicates("MetricKey")[["MetricKey", "MetricLabel"]]
    return dict(zip(labels["MetricKey"], labels["MetricLabel"]))

def _preferred_driver_metric_key(metric_keys: list[str]) -> str | None:
    preferred = [
        "Mid_speed|Min",
        "Mid_Speed|Min",
        "Exit_Speed|Max",
        "Entry_BRK|Max",
        "Entry_DecelG|Max",
        "BRK_Release|Avg",
    ]
    for metric_key in preferred:
        if metric_key in metric_keys:
            return metric_key
    return metric_keys[0] if metric_keys else None

def _driver_metric_lap_options(df: pd.DataFrame) -> list[str]:
    if "Lap" not in df.columns:
        return []
    values = df["Lap"].dropna().tolist()
    if not values:
        return []
    def sort_key(value) -> tuple[int, float | str]:
        try:
            return 0, float(value)
        except (TypeError, ValueError):
            return 1, str(value)

    return _ordered_unique([_format_lap_value(value) for value in sorted(values, key=sort_key)])

def _driver_metric_id_columns(df: pd.DataFrame) -> list[str]:
    candidates = [
        "Event",
        "SessionFolder",
        "Driver",
        "DriverCode",
        "DriverName",
        "StartTime",
        "SessionName",
        "SessionDate",
        "Lap",
        "LapType",
        "LapMarker",
        "EngineName",
        "Run",
        "RunLabel",
        "LapTime_raw",
        "LapTime_s",
        "Tire",
        "SourceFile",
    ]
    return [column for column in candidates if column in df.columns]

def build_driver_metric_long_df(
    df: pd.DataFrame,
    catalog: pd.DataFrame,
    metric_key: str,
    selected_turns: list[str],
) -> pd.DataFrame:
    metric_rows = catalog[catalog["MetricKey"].eq(metric_key)].copy()
    if selected_turns:
        metric_rows = metric_rows[metric_rows["TurnLabel"].isin(selected_turns)]
    if metric_rows.empty:
        return pd.DataFrame()

    id_cols = _driver_metric_id_columns(df)
    metric_cols = metric_rows["Column"].tolist()
    long_df = df[id_cols + metric_cols].melt(
        id_vars=id_cols,
        value_vars=metric_cols,
        var_name="MetricColumn",
        value_name="Value",
    )
    long_df["Value"] = _plot_numeric_series(long_df["Value"])
    long_df = long_df.merge(
        metric_rows[
            [
                "Column",
                "TurnNumber",
                "TurnLabel",
                "Phase",
                "ChannelMetric",
                "Stat",
                "MetricLabel",
            ]
        ],
        left_on="MetricColumn",
        right_on="Column",
        how="left",
    )
    long_df = long_df.dropna(subset=["Value", "TurnLabel"]).copy()
    if "Lap" in long_df.columns:
        long_df["LapLabel"] = long_df["Lap"].map(_format_lap_value)
    return long_df.sort_values(["TurnNumber"], kind="mergesort")

def driver_metric_turn_chart(
    long_df: pd.DataFrame,
    chart_mode: str,
    aggregation: str,
    color_col: str | None,
    title: str,
) -> go.Figure:
    if long_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No valid driver metric values", x=0.5, y=0.5, showarrow=False, font=dict(size=16))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        fig.update_layout(height=520, margin=dict(l=20, r=20, t=50, b=20))
        return fig

    turn_order = long_df.sort_values("TurnNumber", kind="mergesort")["TurnLabel"].drop_duplicates().tolist()
    color_col = color_col if color_col and color_col != "None" and color_col in long_df.columns else None
    hover_cols = [
        column
        for column in ["SessionFolder", "Driver", "LapLabel", "LapMarker", "LapType", "StartTime", "SourceFile"]
        if column in long_df.columns and column != color_col
    ]
    category_orders = {"TurnLabel": turn_order}

    if chart_mode == "Aggregated line":
        agg_map = {"Mean": "mean", "Median": "median", "Min": "min", "Max": "max"}
        group_cols = ["TurnNumber", "TurnLabel"] + ([color_col] if color_col else [])
        plot_df = long_df.groupby(group_cols, dropna=False, as_index=False)["Value"].agg(agg_map.get(aggregation, "mean"))
        plot_df = plot_df.sort_values(["TurnNumber"], kind="mergesort")
        fig = px.line(
            plot_df,
            x="TurnLabel",
            y="Value",
            color=color_col,
            category_orders=category_orders,
            title=title,
        )
        fig.update_traces(mode="lines+markers")
    elif chart_mode == "Lap traces":
        trace_cols = [column for column in ["Driver", "SessionFolder", "LapLabel", "StartTime", "SourceFile"] if column in long_df.columns]
        plot_df = long_df.sort_values(trace_cols + ["TurnNumber"], kind="mergesort").copy()
        line_group = None
        if trace_cols:
            line_group = "__TraceGroup"
            plot_df[line_group] = plot_df[trace_cols].fillna("").astype(str).agg(" | ".join, axis=1)
        fig = px.line(
            plot_df,
            x="TurnLabel",
            y="Value",
            color=color_col,
            line_group=line_group,
            hover_data=hover_cols,
            category_orders=category_orders,
            title=title,
        )
        fig.update_traces(mode="lines+markers")
    elif chart_mode == "Box":
        fig = px.box(
            long_df,
            x="TurnLabel",
            y="Value",
            color=color_col,
            points="all",
            hover_data=hover_cols,
            category_orders=category_orders,
            title=title,
        )
    else:
        fig = px.scatter(
            long_df,
            x="TurnLabel",
            y="Value",
            color=color_col,
            hover_data=hover_cols,
            category_orders=category_orders,
            title=title,
        )

    fig.update_layout(height=560, xaxis_title="Turn", yaxis_title="Value")
    return fig

def numeric_range(df: pd.DataFrame, columns: list[str]) -> tuple[float, float] | None:
    values = []
    for col in columns:
        if col in df.columns:
            values.append(pd.to_numeric(df[col], errors="coerce"))
    if not values:
        return None
    stacked = pd.concat(values, ignore_index=True).dropna()
    if stacked.empty:
        return None
    lower = float(stacked.min())
    upper = float(stacked.max())
    if lower == upper:
        upper = lower + 1.0
    return lower, upper

def axis_range_controls(df: pd.DataFrame, axis_name: str, columns: list[str], key_prefix: str) -> tuple[float, float] | None:
    available_range = numeric_range(df, columns)
    if available_range is None:
        st.caption(f"{axis_name} limits unavailable for non-numeric data.")
        return None

    enabled_key = f"{key_prefix}_{axis_name.lower()}_enabled"
    lower_key = f"{key_prefix}_{axis_name.lower()}_min"
    upper_key = f"{key_prefix}_{axis_name.lower()}_max"
    enabled = persistent_checkbox(f"Set {axis_name} limits", enabled_key, value=False)
    if not enabled:
        return None

    lower_default, upper_default = available_range
    c1, c2 = st.columns(2)
    with c1:
        lower = persistent_number_input(f"{axis_name} min", lower_key, lower_default, format="%.3f")
    with c2:
        upper = persistent_number_input(f"{axis_name} max", upper_key, upper_default, format="%.3f")
    if lower >= upper:
        st.warning(f"{axis_name} min must be lower than {axis_name} max.")
        return None
    return float(lower), float(upper)

def persistent_store_key(key: str) -> str:
    return f"{key}_stored"

def persistent_widget_key(key: str) -> str:
    return f"{key}_widget"

def stored_value(key: str, default=None):
    return st.session_state.get(persistent_store_key(key), st.session_state.get(key, default))

def sync_stored_value(key: str, value) -> None:
    st.session_state[persistent_store_key(key)] = value

def persistent_selectbox(label: str, options: list, key: str, default=None, **kwargs):
    if not options:
        return None
    widget_key = persistent_widget_key(key)
    current = st.session_state.get(widget_key, stored_value(key, default))
    if current not in options:
        current = default if default in options else options[0]
    sync_stored_value(key, current)
    st.session_state[widget_key] = current
    value = st.selectbox(label, options, key=widget_key, **kwargs)
    sync_stored_value(key, value)
    return value

def persistent_multiselect_widget(label: str, options: list[str], key: str, default: list[str] | None = None, **kwargs) -> list[str]:
    widget_key = persistent_widget_key(key)
    current = st.session_state.get(widget_key, stored_value(key, default or []))
    current = [value for value in list(current or []) if value in options]
    sync_stored_value(key, current)
    st.session_state[widget_key] = current
    value = st.multiselect(label, options, key=widget_key, **kwargs)
    value = [item for item in value if item in options]
    sync_stored_value(key, value)
    return value

def persistent_text_input(label: str, key: str, value: str = "", **kwargs) -> str:
    widget_key = persistent_widget_key(key)
    current = st.session_state.get(widget_key, stored_value(key, value))
    sync_stored_value(key, current)
    st.session_state[widget_key] = current
    text = st.text_input(label, key=widget_key, **kwargs)
    sync_stored_value(key, text)
    return text

def persistent_checkbox(label: str, key: str, value: bool = False, **kwargs) -> bool:
    widget_key = persistent_widget_key(key)
    current = bool(st.session_state.get(widget_key, stored_value(key, value)))
    sync_stored_value(key, current)
    st.session_state[widget_key] = current
    checked = st.checkbox(label, key=widget_key, **kwargs)
    sync_stored_value(key, checked)
    return checked

def persistent_number_input(label: str, key: str, value: float, **kwargs) -> float:
    widget_key = persistent_widget_key(key)
    current = st.session_state.get(widget_key, stored_value(key, value))
    if current is None:
        current = value
    sync_stored_value(key, current)
    st.session_state[widget_key] = float(current)
    number = st.number_input(label, key=widget_key, **kwargs)
    sync_stored_value(key, float(number))
    return float(number)

def redline_controls(df: pd.DataFrame, selected_y: list[str], key_prefix: str) -> list[float]:
    available_range = numeric_range(df, selected_y)
    if available_range is None:
        st.caption("Red lines unavailable until a numeric Y axis is selected.")
        return []

    enabled = persistent_checkbox("Show optimal Y range red lines", f"{key_prefix}_redlines_enabled", value=False)
    if not enabled:
        return []

    lower_default, upper_default = available_range
    c1, c2 = st.columns(2)
    with c1:
        lower = persistent_number_input("Optimal min", f"{key_prefix}_redline_min", lower_default, format="%.3f")
    with c2:
        upper = persistent_number_input("Optimal max", f"{key_prefix}_redline_max", upper_default, format="%.3f")
    if lower >= upper:
        st.warning("Optimal min must be lower than optimal max.")
        return []
    return [float(lower), float(upper)]

def selectbox_stable(label: str, options: list, key: str, default=None, **kwargs):
    if not options:
        return None
    if key not in st.session_state or st.session_state[key] not in options:
        st.session_state[key] = default if default in options else options[0]
    return st.selectbox(label, options, key=key, **kwargs)

def multiselect_stable(label: str, options: list[str], key: str, default: list[str] | None = None, **kwargs) -> list[str]:
    if key not in st.session_state:
        st.session_state[key] = default or []
    else:
        st.session_state[key] = [value for value in st.session_state[key] if value in options]
    return st.multiselect(label, options, key=key, **kwargs)

def chart_ids_key(key_prefix: str) -> str:
    return f"{key_prefix}_chart_ids"

def ensure_chart_ids(key_prefix: str) -> list[int]:
    key = chart_ids_key(key_prefix)
    if key not in st.session_state:
        st.session_state[key] = []
    return list(st.session_state[key])

def next_chart_id(key_prefix: str) -> int:
    key = f"{key_prefix}_next_chart_id"
    st.session_state[key] = int(st.session_state.get(key, 0)) + 1
    return st.session_state[key]

def add_chart(key_prefix: str) -> None:
    ids = ensure_chart_ids(key_prefix)
    ids.append(next_chart_id(key_prefix))
    st.session_state[chart_ids_key(key_prefix)] = ids

def delete_chart_state(key_prefix: str, chart_id: int) -> None:
    widget_prefix = f"{key_prefix}_chart_{chart_id}"
    for key in list(st.session_state.keys()):
        if str(key).startswith(widget_prefix):
            del st.session_state[key]

def remove_chart(key_prefix: str, chart_id: int) -> None:
    ids = [current for current in ensure_chart_ids(key_prefix) if current != chart_id]
    st.session_state[chart_ids_key(key_prefix)] = ids
    delete_chart_state(key_prefix, chart_id)

def move_chart(key_prefix: str, chart_id: int, direction: int) -> None:
    ids = ensure_chart_ids(key_prefix)
    index = ids.index(chart_id)
    new_index = index + direction
    if 0 <= new_index < len(ids):
        ids[index], ids[new_index] = ids[new_index], ids[index]
        st.session_state[chart_ids_key(key_prefix)] = ids

def clear_charts(key_prefix: str) -> None:
    for chart_id in ensure_chart_ids(key_prefix):
        delete_chart_state(key_prefix, chart_id)
    st.session_state[chart_ids_key(key_prefix)] = []

def chart_widget_key(key_prefix: str, chart_id: int) -> str:
    return f"{key_prefix}_chart_{chart_id}"

def area_layout_slug(area: str) -> str:
    return area.lower().replace(" ", "_")

def sanitize_layout_name(name: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {" ", "_", "-"} else "_" for char in name.strip())
    cleaned = "_".join(cleaned.split())
    return cleaned or "default"

def layout_dir_for_area(area: str) -> Path:
    return LAYOUT_DIR / area_layout_slug(area)

def layout_path_for_area(area: str, layout_name: str = "default") -> Path:
    return layout_dir_for_area(area) / f"{sanitize_layout_name(layout_name)}.json"

def legacy_layout_path_for_area(area: str) -> Path:
    return LAYOUT_DIR / f"{area_layout_slug(area)}.json"

def layout_option_label(path: Path) -> str:
    try:
        return str(path.relative_to(LAYOUT_DIR)).replace("\\", "/")
    except ValueError:
        return path.name

def layout_path_from_option(area: str, option: str) -> Path:
    if option.endswith(".json") or "/" in option or "\\" in option:
        option_path = Path(option).expanduser()
        return option_path.resolve() if option_path.is_absolute() else (LAYOUT_DIR / option_path).resolve()
    return layout_path_for_area(area, option)

def list_layout_files(root: str | Path) -> list[Path]:
    root_path = Path(str(root).strip()).expanduser()
    if not root_path.exists():
        return []
    if root_path.is_file():
        return [root_path.resolve()] if root_path.suffix.lower() == ".json" else []
    return sorted([path.resolve() for path in root_path.rglob("*.json")], key=lambda path: str(path).lower())

def list_saved_layouts(area: str, search_root: str | Path | None = None) -> list[str]:
    root = search_root or LAYOUT_DIR
    return [str(path) for path in list_layout_files(root)]

def chart_layout_from_state(key_prefix: str, chart_id: int) -> dict[str, Any]:
    widget_key = chart_widget_key(key_prefix, chart_id)
    return {
        "type": stored_value(f"{widget_key}_type", "Line"),
        "title": stored_value(f"{widget_key}_title", ""),
        "x": stored_value(f"{widget_key}_x"),
        "y": stored_value(f"{widget_key}_y", []),
        "color": stored_value(f"{widget_key}_color", "Driver"),
        "symbol": stored_value(f"{widget_key}_symbol", "None"),
        "x_limits_enabled": stored_value(f"{widget_key}_x_enabled", False),
        "x_min": stored_value(f"{widget_key}_x_min"),
        "x_max": stored_value(f"{widget_key}_x_max"),
        "y_limits_enabled": stored_value(f"{widget_key}_y_enabled", False),
        "y_min": stored_value(f"{widget_key}_y_min"),
        "y_max": stored_value(f"{widget_key}_y_max"),
        "redlines_enabled": stored_value(f"{widget_key}_redlines_enabled", False),
        "redline_min": stored_value(f"{widget_key}_redline_min"),
        "redline_max": stored_value(f"{widget_key}_redline_max"),
    }

def driver_metric_turn_layout_from_state(key_prefix: str, chart_id: int) -> dict[str, Any]:
    keys = _driver_metric_turn_keys(key_prefix, chart_id)
    return {
        "title": stored_value(keys["title"], ""),
        "phases": stored_value(keys["phases"], []),
        "metric": stored_value(keys["metric"]),
        "show_empty": bool(stored_value(keys["show_empty"], False)),
        "plot": stored_value(keys["plot"], "Aggregated line"),
        "turns": stored_value(keys["turns"], []),
        "laps": stored_value(keys["laps"], []),
        "color": stored_value(keys["color"], "Driver"),
        "aggregation": stored_value(keys["aggregation"], "Mean"),
    }

def driver_metric_turn_dashboard_layout_from_state(key_prefix: str) -> dict[str, Any]:
    return {
        "grid_columns": stored_value(f"{key_prefix}_grid_columns", 1),
        "charts": [
            driver_metric_turn_layout_from_state(key_prefix, chart_id)
            for chart_id in ensure_chart_ids(key_prefix)
        ],
    }

def save_layout(area: str, key_prefix: str, layout_name: str, save_dir: str | Path | None = None) -> Path:
    target_dir = Path(str(save_dir or LAYOUT_DIR).strip()).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    grid_key = f"{key_prefix}_grid_columns"
    payload = {
        "area": area,
        "name": layout_name,
        "grid_columns": stored_value(grid_key, 3),
        "charts": [chart_layout_from_state(key_prefix, chart_id) for chart_id in ensure_chart_ids(key_prefix)],
    }
    if area == "Driver Metrics":
        payload["driver_metric_turn_dashboard"] = driver_metric_turn_dashboard_layout_from_state(DRIVER_METRICS_TURN_KEY_PREFIX)
    path = target_dir / f"{sanitize_layout_name(layout_name)}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path

def set_stored_and_clear_widget(key: str, value) -> None:
    sync_stored_value(key, value)
    widget_key = persistent_widget_key(key)
    if widget_key in st.session_state:
        del st.session_state[widget_key]

def apply_layout(area: str, key_prefix: str, payload: dict[str, Any]) -> None:
    clear_charts(key_prefix)
    charts = payload.get("charts", [])
    ids = list(range(1, len(charts) + 1))
    st.session_state[chart_ids_key(key_prefix)] = ids
    st.session_state[f"{key_prefix}_next_chart_id"] = len(ids)
    set_stored_and_clear_widget(f"{key_prefix}_grid_columns", int(payload.get("grid_columns", 3)))

    for chart_id, chart in zip(ids, charts):
        widget_key = chart_widget_key(key_prefix, chart_id)
        values = {
            "type": chart.get("type", "Line"),
            "title": chart.get("title") or f"{area} chart {chart_id}",
            "x": chart.get("x"),
            "y": chart.get("y", []),
            "color": chart.get("color", "Driver"),
            "symbol": chart.get("symbol", "None"),
            "x_enabled": bool(chart.get("x_limits_enabled", False)),
            "x_min": chart.get("x_min"),
            "x_max": chart.get("x_max"),
            "y_enabled": bool(chart.get("y_limits_enabled", False)),
            "y_min": chart.get("y_min"),
            "y_max": chart.get("y_max"),
            "redlines_enabled": bool(chart.get("redlines_enabled", False)),
            "redline_min": chart.get("redline_min"),
            "redline_max": chart.get("redline_max"),
        }
        for suffix, value in values.items():
            if value is not None:
                set_stored_and_clear_widget(f"{widget_key}_{suffix}", value)

    if area == "Driver Metrics" and "driver_metric_turn_dashboard" in payload:
        apply_driver_metric_turn_layout(
            DRIVER_METRICS_TURN_KEY_PREFIX,
            payload.get("driver_metric_turn_dashboard") or {},
        )

def load_layout_file(area: str, key_prefix: str, path: str | Path) -> bool:
    path = Path(str(path).strip()).expanduser().resolve()
    if not path.exists():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    apply_layout(area, key_prefix, payload)
    return True

def load_layout(area: str, key_prefix: str, layout_option: str = "default") -> bool:
    path = layout_path_from_option(area, layout_option)
    if not path.exists() and layout_option in {"default", area_layout_slug(area)}:
        path = legacy_layout_path_for_area(area)
    return load_layout_file(area, key_prefix, path) if path.exists() else False

def autoload_layout_once(area: str, key_prefix: str) -> None:
    flag_key = f"{key_prefix}_layout_autoloaded"
    if st.session_state.get(flag_key) or ensure_chart_ids(key_prefix):
        return
    layout_names = list_saved_layouts(area)
    if len(layout_names) == 1 and load_layout_file(area, key_prefix, layout_names[0]):
        st.session_state[flag_key] = True

def chart_option_sets(df: pd.DataFrame) -> dict[str, Any]:
    y_options = plottable_numeric_columns(df)
    x_options = ordered_columns(
        df,
        [
            "LapTime_s",
            "Timing_GapAhead_s",
            "Timing_GapAhead_S1_s",
            "Timing_GapAhead_S2_s",
            "Timing_GapAhead_S3_s",
            "Timing_GapToBest_s",
            "Timing_TopSpeed",
            "Timing_TrackLimits",
            "LapTime_raw",
            "StartTime",
            "Lap",
            "Run",
            "RunLabel",
            "LapType",
            "Driver",
            "SessionFolder",
            "Tire",
        ],
        include_numeric=True,
    )
    color_candidates = [
        "Driver",
        "RunLabel",
        "SessionFolder",
        "LapType",
        "Tire",
        "Timing_GapBand",
        "Timing_SlipstreamFlag",
        "Timing_FlagAtFL",
        "Timing_SourceDriver",
        "Timing_ContextAvailable",
    ]
    symbol_candidates = [
        "SessionFolder",
        "RunLabel",
        "LapType",
        "Driver",
        "Tire",
        "Timing_SlipstreamFlag",
        "Timing_FlagAtFL",
        "Timing_ContextAvailable",
    ]
    color_options = ["None"] + [col for col in color_candidates if col in df.columns]
    symbol_options = ["None"] + [col for col in symbol_candidates if col in df.columns]
    default_x = "LapTime_s" if "LapTime_s" in x_options else ("StartTime" if "StartTime" in x_options else ("Lap" if "Lap" in x_options else x_options[0]))
    default_color = "Driver" if "Driver" in color_options else "None"
    return {
        "y_options": y_options,
        "x_options": x_options,
        "color_options": color_options,
        "symbol_options": symbol_options,
        "default_x": default_x,
        "default_color": default_color,
    }

def ensure_chart_state(df: pd.DataFrame, area: str, key_prefix: str, chart_id: int, chart_number: int) -> dict[str, Any]:
    widget_key = chart_widget_key(key_prefix, chart_id)
    options = chart_option_sets(df)
    y_options = options["y_options"]
    x_options = options["x_options"]
    color_options = options["color_options"]
    symbol_options = options["symbol_options"]
    default_x = options["default_x"]
    default_color = options["default_color"]

    type_key = f"{widget_key}_type"
    title_key = f"{widget_key}_title"
    x_key = f"{widget_key}_x"
    y_key = f"{widget_key}_y"
    color_key = f"{widget_key}_color"
    symbol_key = f"{widget_key}_symbol"

    if type_key not in st.session_state:
        sync_stored_value(type_key, stored_value(type_key, "Line"))
    if stored_value(title_key) is None:
        sync_stored_value(title_key, f"{area} chart {chart_number}")
    if stored_value(x_key) not in x_options:
        sync_stored_value(x_key, default_x)
    current_y = [value for value in list(stored_value(y_key, []) or []) if value in y_options]
    sync_stored_value(y_key, current_y)
    if stored_value(color_key) not in color_options:
        sync_stored_value(color_key, default_color)
    if stored_value(symbol_key) not in symbol_options:
        sync_stored_value(symbol_key, "None")

    return {
        "widget_key": widget_key,
        "type_key": type_key,
        "title_key": title_key,
        "x_key": x_key,
        "y_key": y_key,
        "color_key": color_key,
        "symbol_key": symbol_key,
        **options,
    }

def current_axis_range(df: pd.DataFrame, axis_name: str, columns: list[str], key_prefix: str) -> tuple[float, float] | None:
    enabled_key = f"{key_prefix}_{axis_name.lower()}_enabled"
    lower_key = f"{key_prefix}_{axis_name.lower()}_min"
    upper_key = f"{key_prefix}_{axis_name.lower()}_max"
    if not stored_value(enabled_key, False):
        return None
    available_range = numeric_range(df, columns)
    if available_range is None:
        return None
    lower = stored_value(lower_key, available_range[0])
    upper = stored_value(upper_key, available_range[1])
    if lower >= upper:
        return None
    return float(lower), float(upper)

def current_redlines(df: pd.DataFrame, selected_y: list[str], key_prefix: str) -> list[float]:
    if not stored_value(f"{key_prefix}_redlines_enabled", False):
        return []
    available_range = numeric_range(df, selected_y)
    if available_range is None:
        return []
    lower = stored_value(f"{key_prefix}_redline_min", available_range[0])
    upper = stored_value(f"{key_prefix}_redline_max", available_range[1])
    if lower >= upper:
        return []
    return [float(lower), float(upper)]

def read_chart_config(df: pd.DataFrame, area: str, key_prefix: str, chart_id: int, chart_number: int) -> dict[str, Any]:
    state = ensure_chart_state(df, area, key_prefix, chart_id, chart_number)
    widget_key = state["widget_key"]
    selected_y = list(stored_value(state["y_key"], []) or [])
    x_col = stored_value(state["x_key"])
    return {
        "id": chart_id,
        "number": chart_number,
        "type": stored_value(state["type_key"], "Line"),
        "title": stored_value(state["title_key"], f"{area} chart {chart_number}"),
        "x": x_col,
        "y": selected_y,
        "color": stored_value(state["color_key"], "None"),
        "symbol": stored_value(state["symbol_key"], "None"),
        "x_range": current_axis_range(df, "X", [x_col], widget_key) if x_col else None,
        "y_range": current_axis_range(df, "Y", selected_y, widget_key),
        "redlines": current_redlines(df, selected_y, widget_key),
    }

def build_chart_config(df: pd.DataFrame, area: str, key_prefix: str, chart_id: int, chart_number: int, total_charts: int) -> dict[str, Any]:
    state = ensure_chart_state(df, area, key_prefix, chart_id, chart_number)
    widget_key = state["widget_key"]
    with st.expander(f"Chart {chart_number}", expanded=chart_number == total_charts):
        actions = st.columns([1, 1, 1, 5])
        if actions[0].button("Move up", key=f"{widget_key}_move_up", disabled=chart_number == 1, use_container_width=True):
            move_chart(key_prefix, chart_id, -1)
            st.rerun()
        if actions[1].button("Move down", key=f"{widget_key}_move_down", disabled=chart_number == total_charts, use_container_width=True):
            move_chart(key_prefix, chart_id, 1)
            st.rerun()
        if actions[2].button("Remove", key=f"{widget_key}_remove", use_container_width=True):
            remove_chart(key_prefix, chart_id)
            st.rerun()

        c1, c2, c3, c4 = st.columns([1, 1, 1, 1])

        with c1:
            chart_type = persistent_selectbox("Chart type", ["Line", "Scatter", "Box"], state["type_key"], default="Line")
        with c2:
            title = persistent_text_input("Title", state["title_key"], value=f"{area} chart {chart_number}")
        with c3:
            x_col = persistent_selectbox("X axis", state["x_options"], state["x_key"], default=state["default_x"])
        with c4:
            selected_y = persistent_multiselect_widget("Y axis", state["y_options"], state["y_key"], default=[])

        c4, c5 = st.columns(2)
        with c4:
            color_col = persistent_selectbox("Color", state["color_options"], state["color_key"], default=state["default_color"])
        with c5:
            symbol_col = persistent_selectbox("Symbol", state["symbol_options"], state["symbol_key"], default="None")

        c6, c7, c8 = st.columns(3)
        with c6:
            x_range = axis_range_controls(df, "X", [x_col], widget_key)
        with c7:
            y_range = axis_range_controls(df, "Y", selected_y, widget_key)
        with c8:
            redlines = redline_controls(df, selected_y, widget_key)

    return {
        "id": chart_id,
        "number": chart_number,
        "type": chart_type,
        "title": title,
        "x": x_col,
        "y": selected_y,
        "color": color_col,
        "symbol": symbol_col,
        "x_range": x_range,
        "y_range": y_range,
        "redlines": redlines,
    }

def render_chart_cell(df: pd.DataFrame, config: dict[str, Any]) -> None:
    title = config["title"] or f"Chart {config['number']}"
    if not config["y"]:
        st.info(f"{title}: select a Y axis in the chart controls.")
        return

    fig = custom_xy_chart(
        df,
        x=config["x"],
        y_cols=config["y"],
        chart_type=config["type"],
        color_col=config["color"],
        symbol_col=config["symbol"],
        x_range=config["x_range"],
        y_range=config["y_range"],
        y_ref_lines=config.get("redlines", []),
        title=title,
    )
    st.plotly_chart(fig, use_container_width=True)

def report_export_range_options(total_charts: int, chunk_size: int = 6) -> list[str]:
    if total_charts <= chunk_size:
        return ["all"]
    options = ["all"]
    options.extend(f"{start}:{min(start + chunk_size, total_charts)}" for start in range(0, total_charts, chunk_size))
    return options

def report_export_range_label(option: str, total_charts: int) -> str:
    if option == "all":
        return f"All charts ({total_charts})"
    start, end = [int(value) for value in option.split(":", 1)]
    return f"Charts {start + 1}-{end}"

def parse_report_export_range(option: str, total_charts: int) -> tuple[int, int]:
    if option == "all":
        return 0, total_charts
    start, end = [int(value) for value in option.split(":", 1)]
    return max(0, start), min(total_charts, end)

def apply_report_colorway(fig: go.Figure, color_map: dict[str, str]) -> None:
    for trace in fig.data:
        trace_name = str(trace.name or "")
        if not trace_name:
            continue
        if trace_name not in color_map:
            color_map[trace_name] = REPORT_EXPORT_COLORWAY[len(color_map) % len(REPORT_EXPORT_COLORWAY)]
        color = color_map[trace_name]
        try:
            trace.update(line=dict(color=color))
        except ValueError:
            pass
        try:
            trace.update(marker=dict(color=color))
        except ValueError:
            pass

def apply_report_export_style(fig: go.Figure, width: int, height: int, color_map: dict[str, str]) -> go.Figure:
    apply_report_colorway(fig, color_map)
    fig.update_layout(
        template="plotly_dark",
        width=width,
        height=height,
        paper_bgcolor=REPORT_EXPORT_BG,
        plot_bgcolor=REPORT_EXPORT_BG,
        font=dict(color="#f8fafc", size=10),
        title=dict(x=0.0, xanchor="left", y=0.98, yanchor="top", font=dict(size=13, color="#ffffff")),
        margin=dict(l=54, r=88, t=34, b=46),
        legend=dict(
            x=1.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=8, color="#f8fafc"),
            title_font=dict(size=8, color="#f8fafc"),
        ),
        colorway=REPORT_EXPORT_COLORWAY,
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        tickfont=dict(size=8, color="#f8fafc"),
        title_font=dict(size=10, color="#f8fafc"),
        linecolor=REPORT_EXPORT_GRID_COLOR,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=REPORT_EXPORT_GRID_COLOR,
        zeroline=False,
        tickfont=dict(size=9, color="#f8fafc"),
        title_font=dict(size=10, color="#f8fafc"),
        linecolor=REPORT_EXPORT_GRID_COLOR,
    )
    return fig

def report_chart_figure(
    df: pd.DataFrame,
    config: dict[str, Any],
    width: int,
    height: int,
    color_map: dict[str, str],
    turn_catalog: pd.DataFrame | None = None,
) -> go.Figure:
    title = config.get("title") or f"Chart {config.get('number', '')}"
    if config.get("kind") == "driver_metric_turn":
        if turn_catalog is None or turn_catalog.empty:
            fig = go.Figure()
            fig.add_annotation(text=f"{title}: no turn metric catalog", x=0.5, y=0.5, showarrow=False, font=dict(size=14))
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
        else:
            plot_df = driver_metric_turn_plot_df(df, turn_catalog, config)
            if plot_df.empty:
                fig = go.Figure()
                fig.add_annotation(text=f"{title}: no valid turn metric rows", x=0.5, y=0.5, showarrow=False, font=dict(size=14))
                fig.update_xaxes(visible=False)
                fig.update_yaxes(visible=False)
            else:
                prefix = f"{config.get('aggregation', 'Mean')} " if config.get("plot") == "Aggregated line" else ""
                fig = driver_metric_turn_chart(
                    plot_df,
                    chart_mode=config.get("plot", "Aggregated line"),
                    aggregation=config.get("aggregation", "Mean"),
                    color_col=config.get("color", "Driver"),
                    title=title,
                )
                if title and config.get("plot") == "Aggregated line" and not title.lower().startswith(str(config.get("aggregation", "Mean")).lower()):
                    fig.update_layout(title=f"{prefix}{title}")
    elif not config.get("y"):
        fig = go.Figure()
        fig.add_annotation(text=f"{title}: no Y axis selected", x=0.5, y=0.5, showarrow=False, font=dict(size=14))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
    else:
        fig = custom_xy_chart(
            df,
            x=config["x"],
            y_cols=config["y"],
            chart_type=config["type"],
            color_col=config["color"],
            symbol_col=config["symbol"],
            x_range=config["x_range"],
            y_range=config["y_range"],
            y_ref_lines=config.get("redlines", []),
            title=title,
        )
    return apply_report_export_style(fig, width, height, color_map)

def build_dashboard_export_png(
    df: pd.DataFrame,
    configs: list[dict[str, Any]],
    grid_columns: int,
    image_width: int = REPORT_EXPORT_WIDTH,
    turn_catalog: pd.DataFrame | None = None,
) -> bytes:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for dashboard image export. Run: pip install -r requirements.txt") from exc

    if not configs:
        raise ValueError("No charts available to export.")

    grid_columns = max(1, min(int(grid_columns), len(configs)))
    cell_width = max(320, int(image_width) // grid_columns)
    cell_height = max(240, int(cell_width * REPORT_EXPORT_CHART_ASPECT))
    image_width = cell_width * grid_columns
    rows = math.ceil(len(configs) / grid_columns)
    canvas = Image.new("RGB", (image_width, rows * cell_height), REPORT_EXPORT_BG)
    color_map: dict[str, str] = {}

    for index, config in enumerate(configs):
        fig = report_chart_figure(df, config, cell_width, cell_height, color_map, turn_catalog=turn_catalog)
        try:
            chart_png = fig.to_image(format="png", width=cell_width, height=cell_height, scale=1)
        except Exception as exc:
            raise RuntimeError("Plotly static export needs Kaleido. Run: pip install -r requirements.txt") from exc
        chart_image = Image.open(BytesIO(chart_png)).convert("RGB")
        if chart_image.size != (cell_width, cell_height):
            chart_image = chart_image.resize((cell_width, cell_height))
        x = (index % grid_columns) * cell_width
        y = (index // grid_columns) * cell_height
        canvas.paste(chart_image, (x, y))

    out = BytesIO()
    canvas.save(out, format="PNG", optimize=True)
    return out.getvalue()

def render_report_image_export(
    df: pd.DataFrame,
    area: str,
    key_prefix: str,
    configs: list[dict[str, Any]],
    grid_columns: int,
    turn_catalog: pd.DataFrame | None = None,
) -> None:
    with st.expander("Report image export", expanded=False):
        total_charts = len(configs)
        range_options = report_export_range_options(total_charts)
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            range_option = persistent_selectbox(
                "Chart range",
                range_options,
                f"{key_prefix}_export_range",
                default=range_options[0],
                format_func=lambda value: report_export_range_label(value, total_charts),
            )
        with c2:
            image_width = persistent_number_input(
                "Image width",
                f"{key_prefix}_export_width",
                float(REPORT_EXPORT_WIDTH),
                min_value=900.0,
                max_value=3600.0,
                step=100.0,
                format="%.0f",
            )
        generate = c3.button("Generate PNG", key=f"{key_prefix}_generate_report_png", type="primary", use_container_width=True)

        png_key = f"{key_prefix}_report_export_png"
        filename_key = f"{key_prefix}_report_export_filename"
        if generate:
            start, end = parse_report_export_range(str(range_option), total_charts)
            selected_configs = configs[start:end]
            suffix = "all" if range_option == "all" else f"{start + 1}_{end}"
            filename = f"{area_layout_slug(area)}_report_{suffix}.png"
            try:
                st.session_state[png_key] = build_dashboard_export_png(
                    df,
                    selected_configs,
                    grid_columns,
                    int(image_width),
                    turn_catalog=turn_catalog,
                )
                st.session_state[filename_key] = filename
            except Exception as exc:
                st.error(f"Could not generate PNG: {exc}")

        png_bytes = st.session_state.get(png_key)
        if png_bytes:
            st.download_button(
                "Download PNG",
                data=png_bytes,
                file_name=st.session_state.get(filename_key, f"{area_layout_slug(area)}_report.png"),
                mime="image/png",
                use_container_width=True,
            )

def render_layout_manager(area: str, key_prefix: str) -> None:
    with st.expander("Layout manager", expanded=True):
        save_cols = st.columns([2, 4, 1])
        with save_cols[0]:
            layout_name = persistent_text_input("Save as name", f"{key_prefix}_layout_name", value="default")
        with save_cols[1]:
            save_dir = persistent_text_input("Save folder", f"{key_prefix}_layout_save_dir", value=str(LAYOUT_DIR))
        if save_cols[2].button("Save layout", key=f"{key_prefix}_save_layout", use_container_width=True):
            path = save_layout(area, key_prefix, layout_name, save_dir)
            st.success(f"Layout saved: {path}")
            st.rerun()

        load_cols = st.columns([3, 4, 1])
        with load_cols[0]:
            search_dir = persistent_text_input("Search folder/file", f"{key_prefix}_layout_search_dir", value=str(LAYOUT_DIR))
        saved_layouts = list_saved_layouts(area, search_dir)
        with load_cols[1]:
            selected_layout = persistent_selectbox(
                "Saved layout JSON",
                saved_layouts,
                f"{key_prefix}_selected_layout",
                default=saved_layouts[0] if saved_layouts else None,
            ) if saved_layouts else None
        if load_cols[2].button("Load selected", key=f"{key_prefix}_load_layout", disabled=not selected_layout, use_container_width=True):
            if selected_layout and load_layout_file(area, key_prefix, selected_layout):
                st.success(f"Layout loaded: {selected_layout}")
                st.rerun()

        direct_cols = st.columns([6, 1])
        with direct_cols[0]:
            direct_path = persistent_text_input("Or load exact JSON path", f"{key_prefix}_layout_direct_path", value="")
        if direct_cols[1].button("Load path", key=f"{key_prefix}_load_path_layout", disabled=not direct_path.strip(), use_container_width=True):
            if load_layout_file(area, key_prefix, direct_path):
                st.success(f"Layout loaded: {direct_path}")
                st.rerun()
            else:
                st.error(f"Could not load layout: {direct_path}")

        if not saved_layouts:
            st.caption("No JSON layouts found in the selected search folder/file.")

def render_custom_chart_builder(df: pd.DataFrame, area: str, key_prefix: str) -> None:
    st.markdown("#### Chart dashboard")
    if df.empty:
        st.info("No data available for this report area.")
        return

    autoload_layout_once(area, key_prefix)
    y_options = plottable_numeric_columns(df)
    if not y_options:
        st.warning("No numeric columns available for chart Y axis.")
        return

    controls = st.columns([1, 1, 1, 5])
    if controls[0].button("Add chart", key=f"{key_prefix}_add_chart", type="primary", use_container_width=True):
        add_chart(key_prefix)
        st.rerun()
    with controls[1]:
        grid_columns = persistent_selectbox("Grid columns", [1, 2, 3], f"{key_prefix}_grid_columns", default=3)
    if controls[2].button("Clear charts", key=f"{key_prefix}_clear_charts", use_container_width=True):
        clear_charts(key_prefix)
        st.rerun()

    render_layout_manager(area, key_prefix)

    chart_ids = ensure_chart_ids(key_prefix)
    configs = [
        read_chart_config(df, area, key_prefix, chart_id, index + 1)
        for index, chart_id in enumerate(chart_ids)
    ]
    export_configs = [{**config, "kind": "custom"} for config in configs]
    turn_catalog = None
    if area == "Driver Metrics":
        turn_catalog = driver_metric_catalog(df)
        turn_export_configs = current_driver_metric_turn_export_configs(df, turn_catalog)
        export_configs = turn_export_configs + export_configs

    if export_configs:
        render_report_image_export(
            df,
            area,
            key_prefix,
            export_configs,
            grid_columns,
            turn_catalog=turn_catalog,
        )

    if not chart_ids:
        st.info("Add a chart to start building this dashboard.")
        return

    st.markdown("##### Layout")
    for start in range(0, len(configs), grid_columns):
        row_configs = configs[start : start + grid_columns]
        columns = st.columns(grid_columns)
        for offset, config in enumerate(row_configs):
            with columns[offset]:
                render_chart_cell(df, config)

    st.markdown("##### Chart controls")
    for index, chart_id in enumerate(chart_ids):
        build_chart_config(df, area, key_prefix, chart_id, index + 1, len(chart_ids))

def render_overview(all_df: pd.DataFrame, reports: dict[str, pd.DataFrame]) -> None:
    st.subheader("Event overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{len(all_df):,}")
    c2.metric("Files", f"{all_df['SourceFile'].nunique() if 'SourceFile' in all_df.columns else 0:,}")
    c3.metric("Drivers", f"{all_df['Driver'].nunique() if 'Driver' in all_df.columns else 0:,}")
    c4.metric("Sessions", f"{all_df['SessionFolder'].nunique() if 'SessionFolder' in all_df.columns else 0:,}")
    c5.metric("Areas", f"{all_df['Area'].nunique() if 'Area' in all_df.columns else 0:,}")

    summary = build_session_summary(all_df)
    if not summary.empty:
        st.dataframe(summary, use_container_width=True, hide_index=True)
        dataframe_download_button(summary, "session_summary.csv", "Download session summary")

    st.subheader("Loaded areas")
    area_rows = []
    for area, df in reports.items():
        area_rows.append(
            {
                "Area": area,
                "Rows": len(df),
                "Files": df["SourceFile"].nunique() if not df.empty and "SourceFile" in df.columns else 0,
                "Sessions": df["SessionFolder"].nunique() if not df.empty and "SessionFolder" in df.columns else 0,
                "Drivers": df["Driver"].nunique() if not df.empty and "Driver" in df.columns else 0,
                "Preset": str(preset_path_for_area(area).relative_to(Path(__file__).parent)) if preset_path_for_area(area).exists() else "Missing",
            }
        )
    st.dataframe(pd.DataFrame(area_rows), use_container_width=True, hide_index=True)

def render_performance(df: pd.DataFrame) -> None:
    st.subheader("Performance")
    perf = get_area_df(df, "Performance")
    if perf.empty:
        st.warning("No Performance reports loaded.")
        return

    render_timing_enrichment_panel(perf, "Performance")
    render_custom_chart_builder(perf, "Performance", "custom_performance")

def render_systems(df: pd.DataFrame) -> None:
    st.subheader("Systems")
    sys_df = get_area_df(df, "Systems")
    if sys_df.empty:
        st.warning("No Systems reports loaded.")
        return

    render_timing_enrichment_panel(sys_df, "Systems")
    render_custom_chart_builder(sys_df, "Systems", "custom_systems")

def render_warmup(df: pd.DataFrame) -> None:
    st.subheader("Warm Up")
    warm = get_area_df(df, "Warm Up")
    if warm.empty:
        st.warning("No Warm Up reports loaded.")
        return

    render_timing_enrichment_panel(warm, "Warm Up")
    render_custom_chart_builder(warm, "Warm Up", "custom_warmup")

def _driver_metric_phase_options(active_catalog: pd.DataFrame) -> list[str]:
    phase_values = active_catalog["Phase"].dropna().astype(str).unique().tolist()
    phase_options = [phase for phase in DRIVER_METRIC_PHASE_ORDER if phase in phase_values]
    phase_options.extend(sorted([phase for phase in phase_values if phase not in phase_options]))
    return phase_options

def _driver_metric_metric_options(active_catalog: pd.DataFrame, phase_options: list[str], selected_phases: list[str]) -> list[str]:
    phase_filter = selected_phases or phase_options
    metric_catalog = active_catalog[active_catalog["Phase"].isin(phase_filter)]
    return _ordered_unique(metric_catalog["MetricKey"])

def _driver_metric_turn_options(catalog: pd.DataFrame, metric_key: str | None, show_empty_turns: bool) -> list[str]:
    if not metric_key:
        return []
    metric_rows = catalog[catalog["MetricKey"].eq(metric_key)].copy()
    if not show_empty_turns:
        metric_rows = metric_rows[metric_rows["NonNullCount"].gt(0)]
    return metric_rows.sort_values("TurnNumber", kind="mergesort")["TurnLabel"].drop_duplicates().tolist()

def _driver_metric_color_options(dm: pd.DataFrame) -> list[str]:
    return ["None"] + [
        column
        for column in ["Driver", "SessionFolder", "LapType", "LapMarker", "EngineName", "SourceFile"]
        if column in dm.columns
    ]

def _driver_metric_turn_keys(key_prefix: str, chart_id: int) -> dict[str, str]:
    widget_key = chart_widget_key(key_prefix, chart_id)
    return {
        "widget_key": widget_key,
        "title": f"{widget_key}_title",
        "phases": f"{widget_key}_phases",
        "metric": f"{widget_key}_metric",
        "show_empty": f"{widget_key}_show_empty",
        "plot": f"{widget_key}_plot",
        "turns": f"{widget_key}_turns",
        "laps": f"{widget_key}_laps",
        "color": f"{widget_key}_color",
        "aggregation": f"{widget_key}_aggregation",
    }

def apply_driver_metric_turn_layout(key_prefix: str, payload: dict[str, Any]) -> None:
    clear_charts(key_prefix)
    charts = payload.get("charts", []) if isinstance(payload, dict) else []
    ids = list(range(1, len(charts) + 1))
    st.session_state[chart_ids_key(key_prefix)] = ids
    st.session_state[f"{key_prefix}_next_chart_id"] = len(ids)
    set_stored_and_clear_widget(f"{key_prefix}_grid_columns", int((payload or {}).get("grid_columns", 1)))
    st.session_state[f"{key_prefix}_initialized"] = True

    for chart_id, chart in zip(ids, charts):
        keys = _driver_metric_turn_keys(key_prefix, chart_id)
        values = {
            "title": chart.get("title", ""),
            "phases": chart.get("phases", []),
            "metric": chart.get("metric"),
            "show_empty": bool(chart.get("show_empty", False)),
            "plot": chart.get("plot", "Aggregated line"),
            "turns": chart.get("turns", []),
            "laps": chart.get("laps", []),
            "color": chart.get("color", "Driver"),
            "aggregation": chart.get("aggregation", "Mean"),
        }
        for name, value in values.items():
            if value is not None:
                set_stored_and_clear_widget(keys[name], value)
        st.session_state[f"{keys['turns']}_scope"] = f"{values.get('metric')}|{values.get('show_empty')}"

def ensure_driver_metric_turn_chart_state(
    dm: pd.DataFrame,
    catalog: pd.DataFrame,
    key_prefix: str,
    chart_id: int,
    chart_number: int,
) -> dict[str, Any]:
    active_catalog = catalog[catalog["NonNullCount"].gt(0)].copy()
    label_map = _driver_metric_label_map(catalog)
    phase_options = _driver_metric_phase_options(active_catalog)
    color_options = _driver_metric_color_options(dm)
    lap_options = _driver_metric_lap_options(dm)
    keys = _driver_metric_turn_keys(key_prefix, chart_id)

    if stored_value(keys["title"]) is None:
        sync_stored_value(keys["title"], "")
    selected_phases = [value for value in list(stored_value(keys["phases"], phase_options) or []) if value in phase_options]
    sync_stored_value(keys["phases"], selected_phases)

    metric_options = _driver_metric_metric_options(active_catalog, phase_options, selected_phases)
    default_metric = _preferred_driver_metric_key(metric_options)
    if stored_value(keys["metric"]) not in metric_options:
        sync_stored_value(keys["metric"], default_metric)
    selected_metric = stored_value(keys["metric"], default_metric)

    show_empty_turns = bool(stored_value(keys["show_empty"], False))
    turn_options = _driver_metric_turn_options(catalog, selected_metric, show_empty_turns)
    turn_scope = f"{selected_metric}|{show_empty_turns}"
    if st.session_state.get(f"{keys['turns']}_scope") != turn_scope:
        sync_stored_value(keys["turns"], turn_options)
        st.session_state[persistent_widget_key(keys["turns"])] = turn_options
        st.session_state[f"{keys['turns']}_scope"] = turn_scope
    else:
        selected_turns = [value for value in list(stored_value(keys["turns"], turn_options) or []) if value in turn_options]
        sync_stored_value(keys["turns"], selected_turns)

    selected_laps = [value for value in list(stored_value(keys["laps"], []) or []) if value in lap_options]
    sync_stored_value(keys["laps"], selected_laps)

    if stored_value(keys["plot"], "Aggregated line") not in ["Aggregated line", "Box", "Lap traces", "Scatter"]:
        sync_stored_value(keys["plot"], "Aggregated line")
    if stored_value(keys["color"]) not in color_options:
        sync_stored_value(keys["color"], "Driver" if "Driver" in color_options else color_options[0])
    if stored_value(keys["aggregation"], "Mean") not in ["Mean", "Median", "Min", "Max"]:
        sync_stored_value(keys["aggregation"], "Mean")

    return {
        **keys,
        "active_catalog": active_catalog,
        "label_map": label_map,
        "phase_options": phase_options,
        "metric_options": metric_options,
        "turn_options": turn_options,
        "lap_options": lap_options,
        "color_options": color_options,
    }

def read_driver_metric_turn_config(
    dm: pd.DataFrame,
    catalog: pd.DataFrame,
    key_prefix: str,
    chart_id: int,
    chart_number: int,
) -> dict[str, Any]:
    state = ensure_driver_metric_turn_chart_state(dm, catalog, key_prefix, chart_id, chart_number)
    selected_turns = [value for value in list(stored_value(state["turns"], state["turn_options"]) or []) if value in state["turn_options"]]
    selected_laps = [value for value in list(stored_value(state["laps"], []) or []) if value in state["lap_options"]]
    selected_metric = stored_value(state["metric"])
    metric_label = state["label_map"].get(selected_metric, selected_metric)
    title = stored_value(state["title"], "") or (f"{metric_label} by turn" if metric_label else f"Turn chart {chart_number}")
    return {
        "id": chart_id,
        "number": chart_number,
        "valid": bool(selected_metric and state["turn_options"]),
        "title": title,
        "metric": selected_metric,
        "metric_label": metric_label,
        "turns": selected_turns or state["turn_options"],
        "laps": selected_laps,
        "plot": stored_value(state["plot"], "Aggregated line"),
        "color": stored_value(state["color"], "Driver" if "Driver" in state["color_options"] else "None"),
        "aggregation": stored_value(state["aggregation"], "Mean"),
    }

def current_driver_metric_turn_export_configs(dm: pd.DataFrame, catalog: pd.DataFrame) -> list[dict[str, Any]]:
    if catalog.empty:
        return []
    chart_ids = ensure_chart_ids(DRIVER_METRICS_TURN_KEY_PREFIX)
    configs: list[dict[str, Any]] = []
    for index, chart_id in enumerate(chart_ids):
        config = read_driver_metric_turn_config(
            dm,
            catalog,
            DRIVER_METRICS_TURN_KEY_PREFIX,
            chart_id,
            index + 1,
        )
        config["kind"] = "driver_metric_turn"
        config["export_group"] = "Turn charts"
        configs.append(config)
    return configs

def driver_metric_turn_plot_df(dm: pd.DataFrame, catalog: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    if not config.get("valid"):
        return pd.DataFrame()
    plot_df = build_driver_metric_long_df(dm, catalog, str(config["metric"]), list(config["turns"]))
    selected_laps = list(config.get("laps") or [])
    if selected_laps and "LapLabel" in plot_df.columns:
        plot_df = plot_df[plot_df["LapLabel"].isin(selected_laps)]
    return plot_df

def render_driver_metric_turn_cell(dm: pd.DataFrame, catalog: pd.DataFrame, config: dict[str, Any]) -> None:
    title = config["title"] or f"Turn chart {config['number']}"
    plot_df = driver_metric_turn_plot_df(dm, catalog, config)
    if plot_df.empty:
        st.info(f"{title}: no valid rows for the selected Driver Metrics plot.")
        return

    prefix = f"{config['aggregation']} " if config["plot"] == "Aggregated line" else ""
    fig = driver_metric_turn_chart(
        plot_df,
        chart_mode=config["plot"],
        aggregation=config["aggregation"],
        color_col=config["color"],
        title=title if title else f"{prefix}{config['metric_label']} by turn",
    )
    if title and config["plot"] == "Aggregated line" and not title.lower().startswith(str(config["aggregation"]).lower()):
        fig.update_layout(title=f"{prefix}{title}")
    st.plotly_chart(fig, use_container_width=True, key=f"driver_metrics_turn_plot_{config['id']}")

    download_cols = [
        column
        for column in [
            "SessionFolder",
            "Driver",
            "Lap",
            "LapMarker",
            "LapType",
            "TurnLabel",
            "Phase",
            "ChannelMetric",
            "Stat",
            "Value",
            "SourceFile",
        ]
        if column in plot_df.columns
    ]
    if download_cols:
        st.download_button(
            "Download data",
            data=plot_df[download_cols].to_csv(index=False).encode("utf-8-sig"),
            file_name=f"driver_metrics_by_turn_{config['number']}.csv",
            mime="text/csv",
            key=f"driver_metrics_turn_download_{config['id']}",
            use_container_width=True,
        )

def build_driver_metric_turn_config(
    dm: pd.DataFrame,
    catalog: pd.DataFrame,
    key_prefix: str,
    chart_id: int,
    chart_number: int,
    total_charts: int,
) -> dict[str, Any]:
    state = ensure_driver_metric_turn_chart_state(dm, catalog, key_prefix, chart_id, chart_number)
    keys = state
    with st.expander(f"Turn chart {chart_number}", expanded=chart_number == total_charts):
        actions = st.columns([1, 1, 1, 5])
        if actions[0].button("Move up", key=f"{keys['widget_key']}_move_up", disabled=chart_number == 1, use_container_width=True):
            move_chart(key_prefix, chart_id, -1)
            st.rerun()
        if actions[1].button("Move down", key=f"{keys['widget_key']}_move_down", disabled=chart_number == total_charts, use_container_width=True):
            move_chart(key_prefix, chart_id, 1)
            st.rerun()
        if actions[2].button("Remove", key=f"{keys['widget_key']}_remove", use_container_width=True):
            remove_chart(key_prefix, chart_id)
            st.rerun()

        top = st.columns([1.2, 1.6, 1.6, 1.0])
        with top[0]:
            chart_mode = persistent_selectbox("Plot", ["Aggregated line", "Box", "Lap traces", "Scatter"], keys["plot"], default="Aggregated line")
        with top[1]:
            title = persistent_text_input("Title", keys["title"], value="")
        with top[2]:
            selected_phases = persistent_multiselect_widget(
                "Phases",
                state["phase_options"],
                keys["phases"],
                default=state["phase_options"],
                help="No phase selected means all phases.",
            )
        with top[3]:
            show_empty_turns = persistent_checkbox(
                "Show empty turns",
                keys["show_empty"],
                value=False,
                help="Include configured turn columns even when the selected metric has no values for them.",
            )

        metric_options = _driver_metric_metric_options(state["active_catalog"], state["phase_options"], selected_phases)
        default_metric = _preferred_driver_metric_key(metric_options)
        if stored_value(keys["metric"]) not in metric_options:
            sync_stored_value(keys["metric"], default_metric)

        selected_metric = None
        turn_options: list[str] = []
        if metric_options:
            second = st.columns([1.8, 2.0, 1.1, 1.1])
            with second[0]:
                selected_metric = persistent_selectbox(
                    "Metric",
                    metric_options,
                    keys["metric"],
                    default=default_metric,
                    format_func=lambda value: state["label_map"].get(value, str(value)),
                )
            turn_options = _driver_metric_turn_options(catalog, selected_metric, show_empty_turns)
            turn_scope = f"{selected_metric}|{show_empty_turns}"
            if st.session_state.get(f"{keys['turns']}_scope") != turn_scope:
                sync_stored_value(keys["turns"], turn_options)
                st.session_state[persistent_widget_key(keys["turns"])] = turn_options
                st.session_state[f"{keys['turns']}_scope"] = turn_scope
            with second[1]:
                selected_turns = persistent_multiselect_widget(
                    "Turns",
                    turn_options,
                    keys["turns"],
                    default=turn_options,
                    help="No turn selected means all listed turns.",
                )
            with second[2]:
                selected_laps = persistent_multiselect_widget(
                    "Laps",
                    state["lap_options"],
                    keys["laps"],
                    default=[],
                    help="No lap selected means all laps.",
                ) if state["lap_options"] else []
            with second[3]:
                color_col = persistent_selectbox(
                    "Color",
                    state["color_options"],
                    keys["color"],
                    default="Driver" if "Driver" in state["color_options"] else state["color_options"][0],
                )
        else:
            st.info("No metrics available for the selected phases.")
            selected_turns = []
            selected_laps = []
            color_col = "None"

        bottom = st.columns([1.0, 3.8])
        with bottom[0]:
            aggregation = persistent_selectbox(
                "Aggregation",
                ["Mean", "Median", "Min", "Max"],
                keys["aggregation"],
                default="Mean",
                disabled=chart_mode != "Aggregated line",
            )

    metric_label = state["label_map"].get(selected_metric, selected_metric)
    display_title = title or (f"{metric_label} by turn" if metric_label else f"Turn chart {chart_number}")
    return {
        "id": chart_id,
        "number": chart_number,
        "valid": bool(selected_metric and turn_options),
        "title": display_title,
        "metric": selected_metric,
        "metric_label": metric_label,
        "turns": selected_turns or turn_options,
        "laps": selected_laps,
        "plot": chart_mode,
        "color": color_col,
        "aggregation": aggregation,
    }

def ensure_initial_driver_metric_turn_chart(key_prefix: str) -> None:
    if st.session_state.get(f"{key_prefix}_initialized"):
        return
    if not ensure_chart_ids(key_prefix):
        add_chart(key_prefix)
    st.session_state[f"{key_prefix}_initialized"] = True

def render_driver_metric_turn_panel(dm: pd.DataFrame) -> None:
    st.markdown("#### Metrics by turn")

    catalog = driver_metric_catalog(dm)
    if catalog.empty:
        st.info("No turn-based Driver Metrics columns were found. Expected columns like T01_Entry_BRK_Max.")
        return

    active_catalog = catalog[catalog["NonNullCount"].gt(0)].copy()
    if active_catalog.empty:
        st.info("Driver Metrics columns were found, but the current filters leave no numeric values to plot.")
        return

    key_prefix = DRIVER_METRICS_TURN_KEY_PREFIX
    ensure_initial_driver_metric_turn_chart(key_prefix)

    controls = st.columns([1, 1, 1, 5])
    if controls[0].button("Add turn chart", key=f"{key_prefix}_add_chart", type="primary", use_container_width=True):
        add_chart(key_prefix)
        st.rerun()
    with controls[1]:
        grid_columns = persistent_selectbox("Turn grid columns", [1, 2, 3], f"{key_prefix}_grid_columns", default=1)
    if controls[2].button("Clear turn charts", key=f"{key_prefix}_clear_charts", use_container_width=True):
        clear_charts(key_prefix)
        st.session_state[f"{key_prefix}_initialized"] = True
        st.rerun()

    chart_ids = ensure_chart_ids(key_prefix)
    if not chart_ids:
        st.info("Add a turn chart to compare metrics by corner.")
        return

    configs = [
        read_driver_metric_turn_config(dm, catalog, key_prefix, chart_id, index + 1)
        for index, chart_id in enumerate(chart_ids)
    ]

    st.markdown("##### Turn chart layout")
    for start in range(0, len(configs), grid_columns):
        row_configs = configs[start : start + grid_columns]
        columns = st.columns(grid_columns)
        for offset, config in enumerate(row_configs):
            with columns[offset]:
                render_driver_metric_turn_cell(dm, catalog, config)

    st.markdown("##### Turn chart controls")
    for index, chart_id in enumerate(chart_ids):
        build_driver_metric_turn_config(dm, catalog, key_prefix, chart_id, index + 1, len(chart_ids))

def render_driver_metrics(df: pd.DataFrame) -> None:
    st.subheader("Driver Metrics")
    dm = get_area_df(df, "Driver Metrics")
    if dm.empty:
        st.info("No Driver Metrics reports loaded for this event.")
        return

    render_driver_metric_turn_panel(dm)
    render_timing_enrichment_panel(dm, "Driver Metrics")
    render_custom_chart_builder(dm, "Driver Metrics", "custom_driver_metrics")

def render_explorer(df: pd.DataFrame) -> None:
    st.subheader("Data explorer")
    if df.empty:
        st.warning("No data loaded.")
        return
    cols = list(df.columns)
    default_cols = [c for c in ["Area", "SessionFolder", "Driver", "Run", "RunLabel", "Lap", "LapType", "LapMarker", "LapTime_raw", "LapTime_s", "Tire", "SourceFile"] if c in cols]
    selected_cols = st.multiselect("Columns", cols, default=default_cols or cols[:15])
    st.dataframe(df[selected_cols].head(1000), use_container_width=True, hide_index=True)
    dataframe_download_button(df, "filtered_wintax_reports.csv", "Download filtered data")

def resolve_timing_context_csv_path(path_text: str) -> Path:
    cleaned = (path_text or "").strip().strip('"')
    path = Path(cleaned) if cleaned else DEFAULT_TIMING_CONTEXT_PATH
    if not path.is_absolute():
        path = APP_ROOT / path
    return path.expanduser().resolve()

def resolve_local_path(path_text: str, default_path: Path | None = None) -> Path:
    cleaned = (path_text or "").strip().strip('"')
    path = Path(cleaned) if cleaned else (default_path or APP_ROOT)
    if not path.is_absolute():
        path = APP_ROOT / path
    return path.expanduser().resolve()

def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(APP_ROOT))
    except ValueError:
        return str(path)

def _safe_browser_dir(path: str | Path | None, fallback: Path) -> Path:
    candidate = Path(path).expanduser() if path else fallback
    if candidate.is_file():
        candidate = candidate.parent
    if not candidate.exists() or not candidate.is_dir():
        candidate = fallback
    return candidate.resolve()

def set_browseable_path_value(key: str, value: str) -> None:
    st.session_state[key] = value
    st.session_state[f"{key}_version"] = int(st.session_state.get(f"{key}_version", 0)) + 1

def browseable_path_input(
    label: str,
    *,
    key: str,
    default: str,
    mode: str,
    start_dir: Path,
    suffix: str | None = None,
    help_text: str | None = None,
    browser_ui: str = "expander",
) -> str:
    stored_value = st.session_state.get(key, default)
    version = int(st.session_state.get(f"{key}_version", 0))
    widget_key = f"{key}_widget_{version}"

    value = st.text_input(label, value=stored_value, key=widget_key, help=help_text)
    st.session_state[key] = value

    browse_dir_key = f"{key}_browse_dir"
    current_dir = _safe_browser_dir(st.session_state.get(browse_dir_key), start_dir)
    st.session_state[browse_dir_key] = str(current_dir)

    browser = (
        st.expander(f"Browse for {label.lower()}", expanded=False)
        if browser_ui == "expander"
        else st.container(border=True)
    )
    with browser:
        if browser_ui != "expander":
            st.caption(f"Browse for {label.lower()}")
        st.caption(f"Current folder: `{current_dir}`")
        nav_cols = st.columns([1, 1, 5])
        if nav_cols[0].button("Up", key=f"{key}_up", use_container_width=True):
            st.session_state[browse_dir_key] = str(current_dir.parent)
            st.rerun()
        if mode == "dir" and nav_cols[1].button("Use current folder", key=f"{key}_use_folder", use_container_width=True):
            chosen = current_dir
            set_browseable_path_value(key, _display_path(chosen))
            st.rerun()

        dirs: list[Path] = []
        files: list[Path] = []
        try:
            dirs = sorted([p for p in current_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
            if mode == "file":
                files = sorted(
                    [
                        p for p in current_dir.iterdir()
                        if p.is_file() and (suffix is None or p.name.lower().endswith(suffix.lower()))
                    ],
                    key=lambda p: p.name.lower(),
                )
        except OSError as exc:
            st.warning(f"Could not read folder: {exc}")

        entries: list[tuple[str, Path, str]] = []
        entries.extend((f"[dir] {path.name}", path, "dir") for path in dirs)
        entries.extend((f"[file] {path.name}", path, "file") for path in files)
        if not entries:
            st.info("No matching folders or files in this folder.")
            return value

        selected_label = st.selectbox(
            "Select",
            [entry[0] for entry in entries],
            key=f"{key}_browser_select",
        )
        selected = next(entry for entry in entries if entry[0] == selected_label)
        selected_path, selected_kind = selected[1], selected[2]

        action_cols = st.columns([1, 1, 4])
        if selected_kind == "dir" and action_cols[0].button("Open selected", key=f"{key}_open", use_container_width=True):
            st.session_state[browse_dir_key] = str(selected_path)
            st.rerun()
        can_use = mode == "dir" and selected_kind == "dir" or mode == "file" and selected_kind == "file"
        use_label = "Use selected"
        if can_use and action_cols[1].button(use_label, key=f"{key}_use", use_container_width=True):
            set_browseable_path_value(key, _display_path(selected_path))
            st.rerun()

    return value

def parse_session_filter_text(text: str) -> list[str] | None:
    values = [part.strip() for part in re.split(r"[,;\s]+", text or "") if part.strip()]
    return values or None

def selected_timing_context_path() -> Path:
    default_path_text = str(DEFAULT_TIMING_CONTEXT_PATH.relative_to(APP_ROOT))
    path_text = st.session_state.get("timing_context_csv_path", default_path_text)
    return resolve_timing_context_csv_path(path_text)

def load_selected_timing_context() -> tuple[Path, pd.DataFrame, str | None]:
    path = selected_timing_context_path()
    if not path.exists():
        return path, pd.DataFrame(), f"Timing context CSV not found: {path}"
    try:
        return path, load_timing_context(path), None
    except Exception as exc:
        return path, pd.DataFrame(), f"Could not load timing context: {exc}"

def enrich_with_selected_timing_context(df: pd.DataFrame) -> pd.DataFrame:
    path, timing_df, load_error = load_selected_timing_context()
    if load_error:
        st.session_state["timing_enrichment_summary"] = TimingEnrichmentSummary(
            enabled=False,
            rows=len(df) if isinstance(df, pd.DataFrame) else 0,
            reason=load_error,
        )
        st.session_state["timing_enrichment_path"] = str(path)
        return df

    enriched, summary = enrich_wintax_with_timing_context(df, timing_df)
    st.session_state["timing_enrichment_summary"] = summary
    st.session_state["timing_enrichment_path"] = str(path)
    return enriched

def _preferred_wintax_metric(columns: list[str]) -> str | None:
    preferred_tokens = [
        "twater",
        "t_oil",
        "toil",
        "water",
        "oil",
        "temp",
        "press",
        "lap_time",
    ]
    lower = {col.lower(): col for col in columns}
    for token in preferred_tokens:
        for low, col in lower.items():
            if token in low:
                return col
    return columns[0] if columns else None

def render_timing_enrichment_panel(df: pd.DataFrame, area: str) -> None:
    summary = st.session_state.get("timing_enrichment_summary")
    path = st.session_state.get("timing_enrichment_path")

    if not isinstance(summary, TimingEnrichmentSummary):
        return

    with st.expander("Timing context", expanded=summary.enabled and summary.matched_rows > 0):
        st.caption(f"Selected timing context: `{path}`")
        if not summary.enabled:
            st.info(summary.reason or "No timing context is currently merged.")
            return

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Rows matched", f"{summary.matched_rows:,}")
        c2.metric("Coverage", f"{summary.coverage_pct:.1f}%")
        if "Timing_GapAhead_s" in df.columns:
            low_gap = pd.to_numeric(df["Timing_GapAhead_s"], errors="coerce").between(0.2, 2.5).sum()
            c3.metric("Rows 0.2-2.5s", f"{int(low_gap):,}")
        if "Timing_Slipstream" in df.columns:
            c4.metric("Slipstream rows", f"{int(pd.to_numeric(df['Timing_Slipstream'], errors='coerce').fillna(0).sum()):,}")
        if "Timing_TrackLimits" in df.columns:
            tl_rows = pd.to_numeric(df["Timing_TrackLimits"], errors="coerce").fillna(0).gt(0).sum()
            c5.metric("TL rows", f"{int(tl_rows):,}")

        context_cols = [
            "Event",
            "SessionFolder",
            "Driver",
            "DriverCode",
            "Lap",
            "Timing_SourceDriver",
            "Timing_GapAhead_s",
            "Timing_GapAhead_S1_s",
            "Timing_GapAhead_S2_s",
            "Timing_GapAhead_S3_s",
            "Timing_GapBand",
            "Timing_SlipstreamFlag",
            "Timing_TopSpeed",
            "Timing_GapToBest_s",
            "Timing_TrackLimits",
            "Timing_FlagAtFL",
        ]
        available_context_cols = [col for col in context_cols if col in df.columns]
        if available_context_cols:
            st.dataframe(df[available_context_cols].head(250), use_container_width=True, hide_index=True)

        timing_x_options = [
            col for col in [
                "Timing_GapAhead_s",
                "Timing_GapAhead_S1_s",
                "Timing_GapAhead_S2_s",
                "Timing_GapAhead_S3_s",
                "Timing_GapToBest_s",
                "Timing_TopSpeed",
                "Timing_TrackLimits",
                "Timing_Slipstream",
                "Timing_TopSpeedRank",
            ]
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col])
        ]
        metric_options = [col for col in plottable_numeric_columns(df) if not col.startswith("Timing_")]
        if not timing_x_options or not metric_options:
            return

        default_metric = _preferred_wintax_metric(metric_options)
        quick_cols = st.columns([1, 1, 1])
        with quick_cols[0]:
            x_col = st.selectbox("Timing X", timing_x_options, key=f"{area}_timing_quick_x")
        with quick_cols[1]:
            metric_col = st.selectbox(
                "WinTAX Y",
                metric_options,
                index=metric_options.index(default_metric) if default_metric in metric_options else 0,
                key=f"{area}_timing_quick_y",
            )
        with quick_cols[2]:
            color_options = [col for col in ["Driver", "Timing_GapBand", "Timing_SlipstreamFlag", "Timing_FlagAtFL"] if col in df.columns]
            color_col = st.selectbox("Color", color_options, key=f"{area}_timing_quick_color")

        plot_df = df.dropna(subset=[x_col, metric_col])
        if plot_df.empty:
            st.info("No valid rows for the selected timing correlation.")
            return

        st.plotly_chart(
            custom_xy_chart(
                plot_df,
                x=x_col,
                y_cols=[metric_col],
                chart_type="Scatter",
                color_col=color_col,
                title=f"{area}: {metric_col} vs {x_col}",
            ),
            use_container_width=True,
        )

def _sorted_non_empty_values(series: pd.Series) -> list[str]:
    values = series.dropna().astype(str).str.strip()
    values = values[~values.isin(["", "nan", "None", "<NA>"])]
    return sorted(values.unique().tolist())

def _timing_context_color_column(df: pd.DataFrame) -> str | None:
    for col in ["wintax_driver", "timing_driver", "driver", "driver_code", "car_number"]:
        if col in df.columns and df[col].notna().any():
            return col
    return None

def _render_timing_context_plot(df: pd.DataFrame, y_col: str, title: str) -> None:
    if "lap" not in df.columns or y_col not in df.columns:
        st.info(f"{title}: missing lap or {y_col}.")
        return
    plot_df = df.dropna(subset=["lap", y_col]).copy()
    if plot_df.empty:
        st.info(f"{title}: no valid data.")
        return

    color_col = _timing_context_color_column(plot_df)
    if color_col is None:
        color_col = "car_number"
        plot_df[color_col] = "car"

    plot_df[color_col] = plot_df[color_col].astype(str)
    drivers = _sorted_non_empty_values(plot_df[color_col])
    color_map = {
        driver: REPORT_EXPORT_COLORWAY[index % len(REPORT_EXPORT_COLORWAY)]
        for index, driver in enumerate(drivers)
    }
    group_cols = [color_col] + (["session"] if "session" in plot_df.columns else [])

    fig = go.Figure()
    multiple_sessions = "session" in plot_df.columns and plot_df["session"].nunique() > 1
    for keys, group in plot_df.sort_values(["lap"]).groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        driver = str(keys[0])
        session = str(keys[1]) if len(keys) > 1 else ""
        name = f"{driver} - {session}" if multiple_sessions else driver
        fig.add_trace(
            go.Scatter(
                x=group["lap"],
                y=group[y_col],
                mode="lines+markers",
                name=name,
                marker={"size": 7, "color": color_map.get(driver)},
                line={"color": color_map.get(driver)},
                customdata=group[["session", "car_number"]] if {"session", "car_number"}.issubset(group.columns) else None,
                hovertemplate="lap=%{x}<br>value=%{y}<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Lap",
        yaxis_title=y_col,
        height=360,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend_title=color_col,
    )
    st.plotly_chart(fig, use_container_width=True)

def render_timing_context_page() -> None:
    st.subheader("Timing Context")
    event_root = st.session_state.get("event_root")
    if event_root:
        st.caption(f"WinTAX event loaded: `{Path(event_root).name}`")

    default_path_text = str(DEFAULT_TIMING_CONTEXT_PATH.relative_to(APP_ROOT))
    path_text = browseable_path_input(
        "Timing context CSV path",
        key="timing_context_csv_path",
        default=default_path_text,
        mode="file",
        start_dir=DEFAULT_TIMING_CONTEXT_PATH.parent,
        suffix=".csv",
        help_text="Point this to the own_timing_context.csv generated for the event you are analysing.",
    )
    timing_context_path = resolve_timing_context_csv_path(path_text)
    st.caption(f"Resolved path: `{timing_context_path}`")

    with st.expander("Build timing context from Alkamel folder", expanded=not timing_context_path.exists()):
        default_timing_root = Path(r"E:\Racing Projects\Timing Analysis\Data\2026")
        if not default_timing_root.exists():
            default_timing_root = APP_ROOT
        timing_folder_text = browseable_path_input(
            "Timing event folder",
            key="timing_context_build_folder",
            default="",
            mode="dir",
            start_dir=default_timing_root,
            help_text="Use the raw Alkamel event folder, for example E:\\Racing Projects\\Timing Analysis\\Data\\2026\\F4_26R03MOT.",
            browser_ui="container",
        )
        build_cols = st.columns([1, 1, 2])
        with build_cols[0]:
            session_text = st.text_input(
                "Sessions",
                value=st.session_state.get("timing_context_build_sessions", "Q2"),
                help="Optional filters. Examples: Q2, 02_Q2, FP1 Q1.",
                key="timing_context_build_sessions",
            )
        with build_cols[1]:
            default_event_name = Path(event_root).name if event_root else ""
            event_name = st.text_input(
                "Event name",
                value=st.session_state.get("timing_context_build_event_name", default_event_name),
                help="Use the WinTAX event name when timing and reports use different labels.",
                key="timing_context_build_event_name",
            )
        with build_cols[2]:
            output_text = st.text_input(
                "Output CSV path",
                value=st.session_state.get("timing_context_build_output", path_text),
                key="timing_context_build_output",
            )

        default_team_config = APP_ROOT / "config" / "team_drivers.csv"
        if not default_team_config.exists():
            default_team_config = APP_ROOT / "config" / "team_drivers.example.csv"
        team_config_text = browseable_path_input(
            "Team mapping CSV",
            key="timing_context_build_team_config",
            default=_display_path(default_team_config),
            mode="file",
            start_dir=APP_ROOT / "config",
            suffix=".csv",
            help_text="CSV with car_number, driver_code, wintax_driver, timing_driver, team.",
            browser_ui="container",
        )

        if st.button("Build and load timing context", type="primary", use_container_width=True):
            timing_folder_path = resolve_local_path(timing_folder_text)
            team_config_path = resolve_local_path(team_config_text)
            output_path = resolve_timing_context_csv_path(output_text)
            if not timing_folder_path.exists() or not timing_folder_path.is_dir():
                st.error(f"Timing event folder not found: {timing_folder_path}")
            elif not team_config_path.exists():
                st.error(f"Team mapping CSV not found: {team_config_path}")
            else:
                try:
                    with st.spinner("Building timing context..."):
                        result = build_own_timing_context(
                            timing_folder_path,
                            team_config_path,
                            session_filters=parse_session_filter_text(session_text),
                            event_name=event_name.strip() or None,
                        )
                        if result.dataframe.empty:
                            warning_text = "\n".join(f"- {warning}" for warning in result.warnings) if result.warnings else "- No rows generated."
                            st.error(
                                "Timing context generated 0 rows, so the output CSV was not overwritten. "
                                "Check that the timing folder matches the selected session filter and team mapping."
                            )
                            st.warning("Warnings:\n" + warning_text)
                            return
                        save_timing_context(result.dataframe, output_path)
                    set_browseable_path_value("timing_context_csv_path", _display_path(output_path))
                    st.success(
                        f"Generated {len(result.dataframe):,} rows from "
                        f"{result.sessions_processed}/{result.sessions_seen} session(s)."
                    )
                    if result.warnings:
                        st.warning("Warnings:\n" + "\n".join(f"- {warning}" for warning in result.warnings))
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not build timing context: {exc}")

    if not timing_context_path.exists():
        st.info("No timing context CSV found yet.")
        st.code(
            f'py scripts/build_timing_context.py --timing-folder "E:/Racing Projects/Timing Analysis/Data/2026/F4_26R03MOT" --sessions Q2 --team-config "config/team_drivers.csv" --output "{timing_context_path}"',
            language="powershell",
        )
        return

    try:
        df = load_timing_context(timing_context_path)
    except Exception as exc:
        st.error(f"Could not load timing context: {exc}")
        return

    if df.empty:
        st.warning("Timing context CSV is empty.")
        return

    if event_root and "event" in df.columns:
        timing_events = _sorted_non_empty_values(df["event"])
        wintax_event = Path(event_root).name
        if timing_events and wintax_event not in timing_events:
            st.warning(
                f"WinTAX event loaded: `{wintax_event}`. Timing context event(s): `{', '.join(timing_events)}`. "
                "Check that the selected CSV belongs to the same event."
            )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Sessions", f"{df['session'].nunique() if 'session' in df.columns else 0:,}")
    c3.metric("Cars", f"{df['car_number'].nunique() if 'car_number' in df.columns else 0:,}")
    c4.metric("Laps", f"{df['lap'].nunique() if 'lap' in df.columns else 0:,}")

    filtered = df.copy()
    if "session" in filtered.columns:
        sessions = _sorted_non_empty_values(filtered["session"])
        selected_sessions = st.multiselect("Session", sessions, default=sessions)
        if selected_sessions:
            filtered = filtered[filtered["session"].astype(str).isin(selected_sessions)]

    driver_col = _timing_context_color_column(filtered)
    if driver_col:
        drivers = _sorted_non_empty_values(filtered[driver_col])
        selected_drivers = st.multiselect("Driver", drivers, default=drivers)
        if selected_drivers:
            filtered = filtered[filtered[driver_col].astype(str).isin(selected_drivers)]

    st.dataframe(filtered.head(2000), use_container_width=True, hide_index=True)
    dataframe_download_button(filtered, "own_timing_context_filtered.csv", "Download timing context")

    plot_cols = st.columns(2)
    metrics = [
        ("lap_time_s", "Lap time vs lap"),
        ("gap_to_best_s", "Gap to session best vs lap"),
        ("top_speed", "Top speed vs lap"),
        ("gap_ahead_s", "Gap ahead vs lap"),
        ("gap_ahead_s1_s", "Gap ahead S1 vs lap"),
        ("gap_ahead_s2_s", "Gap ahead S2 vs lap"),
        ("gap_ahead_s3_s", "Gap ahead S3 vs lap"),
    ]
    for index, (metric, title) in enumerate(metrics):
        with plot_cols[index % 2]:
            _render_timing_context_plot(filtered, metric, title)

def render_sidebar_navigation() -> str:
    st.sidebar.title("Navigation")
    pages = ["Overview", "Timing Context", *REPORT_AREAS, "Explorer"]
    page = st.sidebar.radio("Page", pages, key="active_page")
    event_root = st.session_state.get("event_root")
    if event_root:
        st.sidebar.caption(Path(event_root).name)
    return page

def loaded_reports() -> dict[str, pd.DataFrame]:
    reports = st.session_state.get("reports", {})
    return reports if isinstance(reports, dict) else {}

def render_overview_page() -> None:
    event_root = resolve_input_event_root()
    if event_root is not None:
        reports = load_data_ui(event_root)
    else:
        reports = loaded_reports()

    all_df = enrich_with_selected_timing_context(combine_loaded_reports(reports))
    if all_df.empty:
        st.info("Paste a Reports library path, select year/category/event, and load the reports.")
        st.code(
            "Reports/<Year>/<Category>/<Event>/Reports/Performance/<Session>/*.csv\n"
            "Reports/<Year>/<Category>/<Event>/Reports/Systems/<Session>/*.csv\n"
            "Reports/<Year>/<Category>/<Event>/Reports/Warm Up/<Session>/*.csv",
            language="text",
        )
        return

    render_global_filters(all_df)
    filtered = apply_global_filters(all_df)
    render_overview(filtered, reports)

def main() -> None:
    st.title("WinTAX Report Analysis")
    st.caption("Analyse WinTAX report CSV exports by year, category, event, lap type and run.")

    initialise_empty_default_multiselects()
    page = render_sidebar_navigation()
    if page == "Overview":
        render_overview_page()
        return
    if page == "Timing Context":
        render_timing_context_page()
        return

    reports = loaded_reports()
    all_df = enrich_with_selected_timing_context(combine_loaded_reports(reports))
    if all_df.empty:
        st.info("Load an event from the Overview page first.")
        return

    filtered = apply_global_filters(all_df)

    if page == "Performance":
        render_performance(filtered)
    elif page == "Systems":
        render_systems(filtered)
    elif page == "Warm Up":
        render_warmup(filtered)
    elif page == "Driver Metrics":
        render_driver_metrics(filtered)
    elif page == "Explorer":
        render_explorer(filtered)

if __name__ == "__main__":
    main()
