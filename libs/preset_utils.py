"""Preset loading/render support for the WinTAX Report Analysis app.

Presets are JSON files stored in /presets. They define the stable dashboard
sections that should appear for each report area, independent of the event.
The app is intentionally tolerant: if a channel is missing, the section is
shown with a clear missing-channel message instead of breaking.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

PRESET_DIR = Path(__file__).resolve().parents[1] / "presets"
AREA_TO_PRESET_FILE = {
    "Performance": "performance.json",
    "Systems": "systems.json",
    "Warm Up": "warmup.json",
    "Driver Metrics": "driver_metrics.json",
}


def preset_path_for_area(area: str) -> Path:
    return PRESET_DIR / AREA_TO_PRESET_FILE.get(area, f"{area.lower().replace(' ', '_')}.json")


def load_preset(area: str) -> dict[str, Any]:
    path = preset_path_for_area(area)
    if not path.exists():
        return {"page": area, "sections": []}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_all_presets() -> dict[str, dict[str, Any]]:
    return {area: load_preset(area) for area in AREA_TO_PRESET_FILE}


def _column_map(df: pd.DataFrame) -> dict[str, str]:
    return {str(c).lower(): str(c) for c in df.columns}


def resolve_channel(df: pd.DataFrame, channel: str | dict[str, Any]) -> str | None:
    """Resolve a channel specification against a DataFrame.

    Channel specs can be strings or dictionaries:
        "tWater_Avg"
        {"name": "Water temperature", "candidates": ["tWater_Avg", "WaterTemp_Avg"]}
    """
    if df.empty:
        return None
    cmap = _column_map(df)

    if isinstance(channel, str):
        candidates = [channel]
    else:
        candidates = []
        if channel.get("column"):
            candidates.append(channel["column"])
        if channel.get("name"):
            candidates.append(channel["name"])
        candidates.extend(channel.get("candidates", []))

    for candidate in candidates:
        if candidate in df.columns:
            return candidate
        low = str(candidate).lower()
        if low in cmap:
            return cmap[low]
    return None


def resolve_channels(df: pd.DataFrame, channels: list[str | dict[str, Any]] | None) -> list[str]:
    resolved: list[str] = []
    for channel in channels or []:
        col = resolve_channel(df, channel)
        if col and col not in resolved:
            resolved.append(col)
    return resolved


def missing_channels(df: pd.DataFrame, channels: list[str | dict[str, Any]] | None) -> list[str]:
    missing: list[str] = []
    for channel in channels or []:
        if resolve_channel(df, channel) is None:
            if isinstance(channel, str):
                missing.append(channel)
            else:
                missing.append(channel.get("name") or channel.get("column") or "/".join(channel.get("candidates", [])))
    return missing


def section_available_columns(df: pd.DataFrame, section: dict[str, Any]) -> list[str]:
    channels = []
    for plot in section.get("plots", []):
        channels.extend(plot.get("y", []) or [])
        if plot.get("x") and plot.get("x") not in {"Lap", "LapTime_s", "StartTime"}:
            channels.append(plot.get("x"))
    return resolve_channels(df, channels)


def preset_channel_audit(df: pd.DataFrame, preset: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for section in preset.get("sections", []):
        for plot in section.get("plots", []):
            expected = []
            expected.extend(plot.get("y", []) or [])
            x = plot.get("x")
            if x and x not in {"Lap", "LapTime_s", "StartTime"}:
                expected.append(x)
            for channel in expected:
                resolved = resolve_channel(df, channel)
                rows.append(
                    {
                        "Section": section.get("title", ""),
                        "Plot": plot.get("title", plot.get("type", "")),
                        "Expected": channel if isinstance(channel, str) else channel.get("name", channel.get("column", "")),
                        "ResolvedColumn": resolved or "",
                        "Status": "OK" if resolved else "Missing",
                    }
                )
    return pd.DataFrame(rows)
