from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


MERGE_KEY_COLUMNS = ["Event", "SessionFolder", "DriverCode", "Lap"]
TIMING_KEY_COLUMNS = ["event", "session", "driver_code", "lap"]


@dataclass(frozen=True)
class TimingEnrichmentSummary:
    enabled: bool
    rows: int = 0
    matched_rows: int = 0
    coverage_pct: float = 0.0
    reason: str = ""


def _clean_text_key(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
    )


def _clean_code_key(series: pd.Series) -> pd.Series:
    return _clean_text_key(series).str.upper()


def _clean_lap_key(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.round().astype("Int64").astype("string").replace({"<NA>": pd.NA})


def _gap_band(value: object) -> str:
    try:
        gap = float(value)
    except (TypeError, ValueError):
        return "No timing"
    if pd.isna(gap):
        return "No timing"
    if gap < 0.5:
        return "<0.5s"
    if gap < 1.0:
        return "0.5-1.0s"
    if gap < 2.5:
        return "1.0-2.5s"
    if gap < 5.0:
        return "2.5-5.0s"
    return ">=5.0s"


def _normalise_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y", "si", "sí"}


def prepare_timing_context_for_merge(timing_df: pd.DataFrame) -> pd.DataFrame:
    if timing_df is None or timing_df.empty:
        return pd.DataFrame()

    missing = [col for col in TIMING_KEY_COLUMNS if col not in timing_df.columns]
    if missing:
        return pd.DataFrame()

    ctx = timing_df.copy()
    ctx["__timing_event_key"] = _clean_text_key(ctx["event"])
    ctx["__timing_session_key"] = _clean_text_key(ctx["session"])
    ctx["__timing_driver_key"] = _clean_code_key(ctx["driver_code"])
    ctx["__timing_lap_key"] = _clean_lap_key(ctx["lap"])

    out = pd.DataFrame(index=ctx.index)
    out["__timing_event_key"] = ctx["__timing_event_key"]
    out["__timing_session_key"] = ctx["__timing_session_key"]
    out["__timing_driver_key"] = ctx["__timing_driver_key"]
    out["__timing_lap_key"] = ctx["__timing_lap_key"]

    rename_map = {
        "car_number": "Timing_CarNumber",
        "driver_code": "Timing_DriverCode",
        "wintax_driver": "Timing_WinTAXDriver",
        "timing_driver": "Timing_MappedDriver",
        "driver": "Timing_SourceDriver",
        "lap_time_s": "Timing_LapTime_s",
        "lap_time": "Timing_LapTime",
        "s1_s": "Timing_S1_s",
        "s2_s": "Timing_S2_s",
        "s3_s": "Timing_S3_s",
        "top_speed": "Timing_TopSpeed",
        "gap_to_best_s": "Timing_GapToBest_s",
        "s1_gap_to_best_s": "Timing_S1GapToBest_s",
        "s2_gap_to_best_s": "Timing_S2GapToBest_s",
        "s3_gap_to_best_s": "Timing_S3GapToBest_s",
        "gap_ahead_s": "Timing_GapAhead_s",
        "gap_ahead_s1_s": "Timing_GapAhead_S1_s",
        "gap_ahead_s2_s": "Timing_GapAhead_S2_s",
        "gap_ahead_s3_s": "Timing_GapAhead_S3_s",
        "top_speed_rank": "Timing_TopSpeedRank",
        "flag_at_fl": "Timing_FlagAtFL",
        "track_limits_count": "Timing_TrackLimits",
        "source_file": "Timing_SourceFile",
        "hour": "Timing_Hour",
    }
    for source, target in rename_map.items():
        out[target] = ctx[source] if source in ctx.columns else pd.NA

    slip = ctx["slipstream_flag"].map(_normalise_bool) if "slipstream_flag" in ctx.columns else pd.Series(False, index=ctx.index)
    out["Timing_Slipstream"] = slip.astype(int)
    out["Timing_SlipstreamFlag"] = np.where(slip, "Slipstream", "No slipstream")
    out["Timing_GapBand"] = out["Timing_GapAhead_s"].map(_gap_band)
    out["Timing_ContextAvailable"] = 1

    out = out.dropna(subset=["__timing_session_key", "__timing_driver_key", "__timing_lap_key"])
    out = out.drop_duplicates(
        subset=["__timing_event_key", "__timing_session_key", "__timing_driver_key", "__timing_lap_key"],
        keep="first",
    )
    return out.reset_index(drop=True)


def enrich_wintax_with_timing_context(
    df: pd.DataFrame,
    timing_df: pd.DataFrame,
) -> tuple[pd.DataFrame, TimingEnrichmentSummary]:
    if df is None or df.empty:
        return df, TimingEnrichmentSummary(enabled=False, reason="No WinTAX data loaded.")
    if timing_df is None or timing_df.empty:
        return df, TimingEnrichmentSummary(enabled=False, rows=len(df), reason="No timing context loaded.")

    missing = [col for col in MERGE_KEY_COLUMNS if col not in df.columns]
    if missing:
        return df, TimingEnrichmentSummary(
            enabled=False,
            rows=len(df),
            reason=f"WinTAX data is missing merge columns: {', '.join(missing)}",
        )

    ctx = prepare_timing_context_for_merge(timing_df)
    if ctx.empty:
        return df, TimingEnrichmentSummary(
            enabled=False,
            rows=len(df),
            reason="Timing context is missing event/session/driver_code/lap keys.",
        )

    left = df.copy()
    left["__timing_event_key"] = _clean_text_key(left["Event"])
    left["__timing_session_key"] = _clean_text_key(left["SessionFolder"])
    left["__timing_driver_key"] = _clean_code_key(left["DriverCode"])
    left["__timing_lap_key"] = _clean_lap_key(left["Lap"])

    merged = left.merge(
        ctx,
        on=["__timing_event_key", "__timing_session_key", "__timing_driver_key", "__timing_lap_key"],
        how="left",
    )
    matched = merged["Timing_ContextAvailable"].notna()
    merged["Timing_ContextAvailable"] = matched.astype(int)
    merged["Timing_GapBand"] = merged["Timing_GapBand"].fillna("No timing")
    merged["Timing_SlipstreamFlag"] = merged["Timing_SlipstreamFlag"].fillna("No timing")
    if "Timing_Slipstream" in merged.columns:
        merged["Timing_Slipstream"] = pd.to_numeric(merged["Timing_Slipstream"], errors="coerce").fillna(0).astype(int)

    merged = merged.drop(columns=[col for col in merged.columns if col.startswith("__timing_")])
    matched_rows = int(matched.sum())
    coverage = matched_rows / len(merged) * 100 if len(merged) else 0.0
    return merged, TimingEnrichmentSummary(
        enabled=True,
        rows=len(merged),
        matched_rows=matched_rows,
        coverage_pct=coverage,
    )
