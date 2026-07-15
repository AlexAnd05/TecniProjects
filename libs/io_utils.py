"""Input / output utilities for WinTAX report CSVs.

This module is deliberately defensive because WinTAX report exports often contain:
- Metadata rows before the real header.
- One row with channel names and another row with aggregation labels (Info/Avg/Max/Min).
- Repeated channel names (e.g. tWater Min/Max/Avg).
- Occasional formula columns or trailing blank columns.
- Latin-1 encoded driver names.
"""

from __future__ import annotations

import csv
import io
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

REPORT_AREAS = ["Performance", "Systems", "Warm Up", "Driver Metrics"]
KNOWN_INFO_COLUMNS = {
    "SessionDate",
    "TrackName",
    "SessionComment",
    "SessionName",
    "Run_Name",
    "DriverName",
    "StartTime",
    "LapMarker",
    "Lap",
    "LapTime",
    "DistanceLap",
    "EngineName",
    "Tire",
}
KNOWN_HEADER_TOKENS = {
    "SessionDate",
    "DriverName",
    "StartTime",
    "LapMarker",
    "LapTime",
    "Run_Name",
    "SessionName",
    "EngineName",
}
MISSING_VALUES = {"", "-", "--", "---", "nan", "NaN", "NAN", "None", "none", "null", "NULL"}


def has_report_areas(path: str | Path) -> bool:
    """Return True when a folder looks like a WinTAX Reports directory."""
    path = Path(path)
    return path.is_dir() and any((path / area).is_dir() for area in REPORT_AREAS)


def is_event_root(path: str | Path) -> bool:
    """Return True when a folder contains a WinTAX Reports directory."""
    path = Path(path)
    return path.is_dir() and has_report_areas(path / "Reports")


def list_child_dirs(path: str | Path) -> list[Path]:
    path = Path(path).expanduser()
    if not path.exists() or not path.is_dir():
        return []
    return sorted([p for p in path.iterdir() if p.is_dir()], key=lambda p: p.name.lower())


def list_report_library_years(path: str | Path) -> list[str]:
    return [p.name for p in list_child_dirs(path)]


def list_report_library_categories(path: str | Path, year: str) -> list[str]:
    return [p.name for p in list_child_dirs(Path(path) / year)]


def list_report_library_events(path: str | Path, year: str, category: str) -> list[str]:
    category_path = Path(path) / year / category
    events = [p.name for p in list_child_dirs(category_path) if is_event_root(p)]
    if events:
        return events
    return [p.name for p in list_child_dirs(category_path)]


def event_root_from_library_selection(path: str | Path, year: str, category: str, event: str) -> Path:
    return (Path(path).expanduser() / year / category / event).resolve()


@dataclass(frozen=True)
class ReportFileInfo:
    path: Path
    area: str
    session_folder: str
    event_name: str
    driver_code: Optional[str]
    file_session: Optional[str]


def _read_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="latin-1", errors="replace")


def _csv_rows(path: Path) -> list[list[str]]:
    text = _read_text(path)
    # WinTAX reports are normally comma-separated, but this keeps us safe.
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
        dialect.delimiter = ","
    return list(csv.reader(io.StringIO(text), dialect))


def _sanitize_column_name(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return "Unnamed"
    # Formula headers can be long and contain punctuation / commas.
    if name.startswith("="):
        name = "Formula_" + re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")[:60]
    name = name.replace("/", "_").replace("\\", "_")
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^A-Za-z0-9_\.\-]+", "_", name).strip("_")
    return name or "Unnamed"


def _find_header_row(rows: list[list[str]]) -> int:
    """Find the row containing the actual report header."""
    best_idx = 0
    best_score = -1
    for idx, row in enumerate(rows[:20]):
        cells = {cell.strip() for cell in row}
        score = len(cells.intersection(KNOWN_HEADER_TOKENS))
        # Prefer longer rows with several known tokens.
        score += min(len(row), 20) / 100.0
        if score > best_score:
            best_idx = idx
            best_score = score
    return best_idx


def _make_unique_columns(header: list[str], stats: Optional[list[str]] = None) -> list[str]:
    stats = stats or []
    n = max(len(header), len(stats))
    cols: list[str] = []
    seen: dict[str, int] = {}

    for idx in range(n):
        base_raw = header[idx] if idx < len(header) else "Unnamed"
        stat_raw = stats[idx] if idx < len(stats) else ""
        base = _sanitize_column_name(base_raw)
        stat = _sanitize_column_name(stat_raw)

        if base == "Unnamed":
            candidate = f"Unnamed_{idx+1}"
        elif stat and stat.lower() not in {"info", "unnamed"}:
            candidate = f"{base}_{stat}"
        else:
            candidate = base

        # For key info columns, preserve the original name when possible.
        if base_raw.strip() in KNOWN_INFO_COLUMNS and (not stat_raw or stat_raw.strip().lower() == "info"):
            candidate = base

        original_candidate = candidate
        count = seen.get(original_candidate, 0)
        if count:
            candidate = f"{original_candidate}_{count+1}"
            while candidate in seen:
                count += 1
                candidate = f"{original_candidate}_{count+1}"
        seen[original_candidate] = seen.get(original_candidate, 0) + 1
        seen[candidate] = seen.get(candidate, 0) + 1
        cols.append(candidate)
    return cols


def _parse_meta(rows: list[list[str]]) -> dict[str, str]:
    meta: dict[str, str] = {}
    if len(rows) >= 2 and rows[0] and rows[1]:
        keys = [str(x).strip() for x in rows[0]]
        vals = [str(x).strip() for x in rows[1]]
        for key, value in zip(keys, vals):
            if key:
                meta[f"Meta_{_sanitize_column_name(key)}"] = value
    return meta


def _normalise_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    # Avoid pandas downcasting warnings from DataFrame.replace on mixed dtypes.
    return df.mask(df.isin(MISSING_VALUES))


def _convert_possible_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    text_cols = {
        "SessionDate",
        "TrackName",
        "SessionComment",
        "SessionName",
        "DriverName",
        "Driver",
        "DriverCode",
        "StartTime",
        "LapMarker",
        "EngineName",
        "Event",
        "Area",
        "ReportType",
        "SessionFolder",
        "SourceFile",
        "SourcePath",
        "FileSession",
        "Device",
        "Run",
        "RunLabel",
        "LapType",
        "LapTime_raw",
    }
    for col in df.columns:
        if col in text_cols or col.startswith("Meta_"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        series = df[col].astype(str).str.strip().str.replace(",", ".", regex=False)
        converted = pd.to_numeric(series, errors="coerce")
        # Convert if a meaningful amount of non-null values are numeric.
        valid_original = df[col].notna().sum()
        valid_converted = converted.notna().sum()
        if valid_original and valid_converted / valid_original >= 0.65:
            df[col] = converted
    return df


def time_to_seconds(value) -> float:
    """Convert WinTAX time formats to seconds.

    Supported examples:
    - 1:34.630
    - 2:16.444
    - 0:01:34.630
    - 94.630
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    s = str(value).strip().replace(",", ".")
    if not s or s in MISSING_VALUES:
        return np.nan
    try:
        if ":" not in s:
            return float(s)
        parts = [float(p) for p in s.split(":")]
        if len(parts) == 2:
            minutes, seconds = parts
            return minutes * 60 + seconds
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return hours * 3600 + minutes * 60 + seconds
    except ValueError:
        return np.nan
    return np.nan


def seconds_to_laptime(seconds: float) -> str:
    if seconds is None or pd.isna(seconds):
        return ""
    minutes = int(seconds // 60)
    rem = seconds - minutes * 60
    return f"{minutes}:{rem:06.3f}"


def _first_existing_column(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    columns = list(df.columns)
    lower_map = {c.lower(): c for c in columns}
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    for candidate in candidates:
        cand = candidate.lower()
        for col in columns:
            if col.lower().startswith(cand.lower()):
                return col
    return None


def classify_lap_marker(value) -> str:
    if value is None or pd.isna(value):
        return "Push"
    marker = str(value).strip()
    return marker if marker else "Push"


def _parse_filename(path: Path) -> tuple[Optional[str], Optional[str]]:
    """Extract driver code and session from names like F4_26R01VLC_APE_Q1_all.csv."""
    stem = path.stem
    parts = stem.split("_")
    if len(parts) >= 4:
        # ..._<driver>_<session>_all
        driver_code = parts[-3] if parts[-1].lower() == "all" else parts[-2]
        file_session = parts[-2] if parts[-1].lower() == "all" else parts[-1]
        return driver_code, file_session
    return None, None


def describe_report_file(path: Path, area: str, reports_root: Path) -> ReportFileInfo:
    session_folder = path.parent.name
    event_name = reports_root.parent.name if reports_root.name.lower() == "reports" else reports_root.name
    driver_code, file_session = _parse_filename(path)
    return ReportFileInfo(
        path=path,
        area=area,
        session_folder=session_folder,
        event_name=event_name,
        driver_code=driver_code,
        file_session=file_session,
    )


def read_wintax_report_csv(path: str | Path, area: str | None = None, session_folder: str | None = None, event_name: str | None = None) -> pd.DataFrame:
    """Read one WinTAX report CSV into a clean DataFrame."""
    path = Path(path)
    rows = _csv_rows(path)
    if not rows:
        return pd.DataFrame()

    header_idx = _find_header_row(rows)
    header = rows[header_idx]
    stats = rows[header_idx + 1] if header_idx + 1 < len(rows) else []
    cols = _make_unique_columns(header, stats)

    data_rows = rows[header_idx + 2 :]
    if not data_rows:
        return pd.DataFrame(columns=cols)

    max_len = max([len(cols)] + [len(r) for r in data_rows])
    if max_len > len(cols):
        cols = cols + [f"Extra_{i+1}" for i in range(max_len - len(cols))]

    fixed_rows = []
    for row in data_rows:
        if not any(str(cell).strip() for cell in row):
            continue
        fixed = list(row[:max_len]) + [""] * max(0, max_len - len(row))
        fixed_rows.append(fixed)

    df = pd.DataFrame(fixed_rows, columns=cols)
    df = _normalise_missing_values(df)

    meta = _parse_meta(rows)
    for key, value in meta.items():
        df[key] = value

    driver_code, file_session = _parse_filename(path)
    df["SourceFile"] = path.name
    df["SourcePath"] = str(path)
    df["Area"] = area or "Unknown"
    df["ReportType"] = area or "Unknown"
    df["SessionFolder"] = session_folder or path.parent.name
    df["Event"] = event_name or path.parents[2].name if len(path.parents) >= 3 else "Unknown"
    df["DriverCode"] = driver_code
    df["FileSession"] = file_session

    # Canonical helper columns.
    driver_col = _first_existing_column(df, ["DriverName", "Driver", "Meta_Driver"])
    if driver_col:
        df["Driver"] = df[driver_col]
    elif driver_code:
        df["Driver"] = driver_code

    run_col = _first_existing_column(df, ["Run_Name", "Run", "RunName"])
    if run_col:
        df["Run"] = df[run_col]

    lap_col = _first_existing_column(df, ["Lap", "Lap_Number", "LapNumber"])
    if lap_col:
        df["Lap"] = pd.to_numeric(df[lap_col], errors="coerce")

    start_col = _first_existing_column(df, ["StartTime", "Start_Time"])
    if start_col:
        df["StartTime"] = df[start_col]

    marker_col = _first_existing_column(df, ["LapMarker", "Lap_Marker"])
    if marker_col:
        df["LapMarker"] = df[marker_col].fillna("")
    else:
        df["LapMarker"] = ""
    df["LapType"] = df["LapMarker"].apply(classify_lap_marker)

    laptime_col = _first_existing_column(df, ["LapTime", "LapTime_Info"])
    if laptime_col:
        df["LapTime_raw"] = df[laptime_col]
        df["LapTime_s"] = df[laptime_col].apply(time_to_seconds)
        df["LapTime_fmt"] = df["LapTime_s"].apply(seconds_to_laptime)

    tire_col = _first_existing_column(df, ["Tire"])
    if tire_col:
        df["Tire"] = df[tire_col]

    df = _convert_possible_numeric_columns(df)
    if "Run" in df.columns:
        df["RunLabel"] = df["Run"].map(lambda value: "No run" if pd.isna(value) else str(value).strip())
    return df


def find_event_root(path: str | Path) -> Path:
    """Return the event root that contains Reports/.

    Accepts either the event root, the Reports folder itself, or a parent folder.
    """
    path = Path(path).expanduser().resolve()
    if path.name.lower() == "reports" and has_report_areas(path):
        return path.parent
    if is_event_root(path):
        return path
    candidates = [p.parent for p in path.rglob("Reports") if p.is_dir() and has_report_areas(p)]
    if not candidates:
        raise FileNotFoundError(f"No 'Reports' folder found below: {path}")
    # Prefer the shallowest candidate.
    return sorted(candidates, key=lambda p: len(p.parts))[0]


def list_available_sessions(event_root: str | Path) -> list[str]:
    reports_root = find_event_root(event_root) / "Reports"
    sessions = set()
    for area in REPORT_AREAS:
        area_dir = reports_root / area
        if area_dir.exists():
            sessions.update(p.name for p in area_dir.iterdir() if p.is_dir())
    return sorted(sessions)


def list_available_areas(event_root: str | Path) -> list[str]:
    reports_root = find_event_root(event_root) / "Reports"
    return [area for area in REPORT_AREAS if (reports_root / area).exists()]


def load_event_reports(
    event_root: str | Path,
    areas: Optional[list[str]] = None,
    sessions: Optional[list[str]] = None,
) -> dict[str, pd.DataFrame]:
    """Load all WinTAX report CSVs for an event.

    Returns a dictionary keyed by area. Missing areas return an empty DataFrame.
    """
    event_root = find_event_root(event_root)
    reports_root = event_root / "Reports"
    requested_areas = areas or REPORT_AREAS
    requested_sessions = set(sessions or [])

    output: dict[str, pd.DataFrame] = {}
    for area in requested_areas:
        area_dir = reports_root / area
        frames: list[pd.DataFrame] = []
        if area_dir.exists():
            for csv_path in sorted(area_dir.glob("*/*.csv")):
                if requested_sessions and csv_path.parent.name not in requested_sessions:
                    continue
                info = describe_report_file(csv_path, area, reports_root)
                try:
                    df = read_wintax_report_csv(
                        csv_path,
                        area=info.area,
                        session_folder=info.session_folder,
                        event_name=info.event_name,
                    )
                    if not df.empty:
                        frames.append(df)
                except Exception as exc:  # keep app alive; expose issue in frame
                    frames.append(
                        pd.DataFrame(
                            {
                                "Area": [area],
                                "SessionFolder": [csv_path.parent.name],
                                "SourceFile": [csv_path.name],
                                "LoadError": [str(exc)],
                            }
                        )
                    )
        output[area] = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    output = enrich_reports_with_lap_times(output)
    return output


def enrich_reports_with_lap_times(reports: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Copy Performance lap-time columns into other report areas when possible."""
    perf = reports.get("Performance")
    if perf is None or perf.empty or "LapTime_s" not in perf.columns:
        return reports

    possible_keys = ["Event", "SessionFolder", "Driver", "DriverCode", "Lap"]
    keys = [key for key in possible_keys if key in perf.columns]
    if len(keys) < 3:
        return reports

    lap_time_cols = [col for col in ["LapTime_raw", "LapTime_s", "LapTime_fmt"] if col in perf.columns]
    lookup = perf[keys + lap_time_cols].dropna(subset=["LapTime_s"]).drop_duplicates(subset=keys)
    if lookup.empty:
        return reports

    enriched: dict[str, pd.DataFrame] = {}
    for area, df in reports.items():
        if df.empty or area == "Performance" or "LapTime_s" in df.columns:
            enriched[area] = df
            continue

        area_keys = [key for key in keys if key in df.columns]
        if len(area_keys) != len(keys):
            enriched[area] = df
            continue

        enriched[area] = df.merge(lookup, on=keys, how="left")
    return enriched


def combine_loaded_reports(reports: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = [df for df in reports.values() if isinstance(df, pd.DataFrame) and not df.empty]
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def extract_zip_to_temp(uploaded_file) -> Path:
    """Extract a Streamlit UploadedFile ZIP into a temp folder and return the event root."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="report_analysis_"))
    zip_path = tmp_dir / "uploaded_reports.zip"
    zip_path.write_bytes(uploaded_file.getvalue())
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_dir)
    return find_event_root(tmp_dir)


def numeric_columns(df: pd.DataFrame, exclude: Optional[Iterable[str]] = None) -> list[str]:
    exclude_set = set(exclude or [])
    return [c for c in df.columns if c not in exclude_set and pd.api.types.is_numeric_dtype(df[c])]
