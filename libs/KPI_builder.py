"""KPI builders for the WinTAX Report Analysis app."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .io_utils import seconds_to_laptime

INVALID_FAST_LAP_MARKERS = {"out", "box", "in", "pit", "pit in", "pit out"}


def _clean_lap_marker(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def valid_lap_mask(df: pd.DataFrame, max_lap_time_s: float | None = None) -> pd.Series:
    if df.empty or "LapTime_s" not in df.columns:
        return pd.Series(False, index=df.index)
    mask = df["LapTime_s"].notna() & (df["LapTime_s"] > 0)
    if "LapMarker" in df.columns:
        markers = _clean_lap_marker(df["LapMarker"]).str.lower()
        mask &= ~markers.isin(INVALID_FAST_LAP_MARKERS)
        mask &= ~markers.str.contains("out|box|pit|in lap", regex=True, na=False)
    if max_lap_time_s is not None:
        mask &= df["LapTime_s"] <= max_lap_time_s
    return mask


def build_best_lap_table(df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    """Best lap per group with gap to global best within the input selection."""
    if df.empty or "LapTime_s" not in df.columns:
        return pd.DataFrame()
    group_cols = group_cols or ["SessionFolder", "Driver"]
    available_group_cols = [c for c in group_cols if c in df.columns]
    mask = valid_lap_mask(df)
    working = df.loc[mask].copy()
    if working.empty:
        return pd.DataFrame()
    idx = working.groupby(available_group_cols, dropna=False)["LapTime_s"].idxmin()
    out_cols = [c for c in ["Event", "Area", "SessionFolder", "Driver", "DriverCode", "Run", "Lap", "LapMarker", "LapTime_raw", "LapTime_s", "Tire", "SourceFile"] if c in working.columns]
    best = working.loc[idx, out_cols].copy().sort_values(["SessionFolder", "LapTime_s"])
    global_best = best["LapTime_s"].min()
    best["GapToBest_s"] = best["LapTime_s"] - global_best
    best["LapTime"] = best["LapTime_s"].apply(seconds_to_laptime)
    best["GapToBest"] = best["GapToBest_s"].map(lambda x: f"+{x:.3f}" if pd.notna(x) else "")
    ordered = [c for c in ["SessionFolder", "Driver", "Lap", "LapMarker", "LapTime", "GapToBest", "Run", "Tire", "SourceFile"] if c in best.columns]
    return best[ordered + [c for c in best.columns if c not in ordered]]


def build_session_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    group_cols = [c for c in ["Area", "SessionFolder", "Driver"] if c in df.columns]
    if not group_cols:
        return pd.DataFrame()
    agg = {"SourceFile": "nunique"}
    if "Lap" in df.columns:
        agg["Lap"] = "count"
    if "LapTime_s" in df.columns:
        agg["LapTime_s"] = ["min", "median", "count"]
    summary = df.groupby(group_cols, dropna=False).agg(agg)
    summary.columns = ["_".join([str(x) for x in col if x]) for col in summary.columns.to_flat_index()]
    summary = summary.reset_index()
    if "LapTime_s_min" in summary.columns:
        summary["BestLap"] = summary["LapTime_s_min"].apply(seconds_to_laptime)
    return summary


def build_metric_delta_table(df: pd.DataFrame, metric: str, group_cols: list[str] | None = None) -> pd.DataFrame:
    if df.empty or metric not in df.columns:
        return pd.DataFrame()
    group_cols = group_cols or ["SessionFolder", "Driver"]
    group_cols = [c for c in group_cols if c in df.columns]
    if not group_cols:
        return pd.DataFrame()
    working = df.dropna(subset=[metric]).copy()
    if working.empty:
        return pd.DataFrame()
    out = working.groupby(group_cols, dropna=False)[metric].agg(["count", "mean", "min", "max", "std"]).reset_index()
    best_value = out["mean"].min()
    out["DeltaToMinMean"] = out["mean"] - best_value
    return out


def build_system_check_table(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    if df.empty or not metrics:
        return pd.DataFrame()
    group_cols = [c for c in ["SessionFolder", "Driver"] if c in df.columns]
    available_metrics = [m for m in metrics if m in df.columns]
    if not group_cols or not available_metrics:
        return pd.DataFrame()
    long_df = df[group_cols + available_metrics].melt(
        id_vars=group_cols,
        value_vars=available_metrics,
        var_name="Metric",
        value_name="Value",
    ).dropna(subset=["Value"])
    if long_df.empty:
        return pd.DataFrame()
    return (
        long_df.groupby(group_cols + ["Metric"], dropna=False)["Value"]
        .agg(count="count", min="min", max="max", mean="mean", std="std")
        .reset_index()
    )


def add_relative_metric(df: pd.DataFrame, metric: str, by: list[str] | None = None) -> pd.DataFrame:
    """Add a delta-to-min column for a selected metric."""
    if df.empty or metric not in df.columns:
        return df
    by = [c for c in (by or ["SessionFolder"]) if c in df.columns]
    out = df.copy()
    name = f"{metric}_DeltaToBest"
    if by:
        out[name] = out[metric] - out.groupby(by)[metric].transform("min")
    else:
        out[name] = out[metric] - out[metric].min()
    return out
