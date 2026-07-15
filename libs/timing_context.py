from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


OUTPUT_COLUMNS = [
    "event",
    "session",
    "car_number",
    "driver_code",
    "wintax_driver",
    "timing_driver",
    "lap",
    "lap_time_s",
    "lap_time",
    "s1_s",
    "s2_s",
    "s3_s",
    "top_speed",
    "gap_to_best_s",
    "s1_gap_to_best_s",
    "s2_gap_to_best_s",
    "s3_gap_to_best_s",
    "gap_ahead_s",
    "gap_ahead_s1_s",
    "gap_ahead_s2_s",
    "gap_ahead_s3_s",
    "slipstream_flag",
    "top_speed_rank",
    "flag_at_fl",
    "track_limits_count",
    "source_file",
]

EXTRA_OUTPUT_COLUMNS = [
    "hour",
    "driver",
    "team",
    "source_path",
]

TEAM_CONFIG_COLUMNS = [
    "car_number",
    "driver_code",
    "wintax_driver",
    "timing_driver",
    "team",
]

MISSING_VALUES = {"", "-", "--", "---", "nan", "NaN", "NAN", "None", "none", "null", "NULL", "<NA>"}

COLUMN_ALIASES = {
    "car_number": ["car_number", "number", "nr", "no", "no.", "car", "driver_number"],
    "driver": ["driver_name", "driver", "name", "driver_shortname", "driver_abbname"],
    "driver_first": ["driver_firstname", "firstname", "first_name"],
    "driver_second": ["driver_secondname", "surname", "lastname", "last_name"],
    "team": ["team", "entrant", "constructor", "team_name"],
    "lap": ["lap_number", "lap", "laps", "lapnumber"],
    "lap_time": ["lap_time", "laptime", "lap_tm", "laptm", "time", "fl_time", "best_lap_time"],
    "s1": ["s1_seconds", "s1_large", "s1", "sector_1_time", "sector1_seconds", "sector1"],
    "s2": ["s2_seconds", "s2_large", "s2", "sector_2_time", "sector2_seconds", "sector2"],
    "s3": ["s3_seconds", "s3_large", "s3", "sector_3_time", "sector3_seconds", "sector3"],
    "top_speed": ["top_speed", "vmax", "speedtrap_hs", "speedtrap_s1", "speedtrap_s2", "speedtrap_s3", "fl_kph", "best_lap_kph"],
    "avg_speed": ["kph", "kmh", "spd", "speed"],
    "hour": ["hour", "time_of_day", "passing_tm", "time_utc_str"],
    "elapsed": ["elapsed", "elapsed_tm", "racetime"],
    "flag_at_fl": ["flag_at_fl", "flag", "rec_type"],
}


@dataclass
class SessionFiles:
    session_dir: Path
    analysis: Path | None = None
    classification: Path | None = None
    weather: Path | None = None
    track_limits: Path | None = None


@dataclass
class TimingContextResult:
    dataframe: pd.DataFrame
    sessions_processed: int = 0
    sessions_seen: int = 0
    cars_found: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def normalise_column_name(name: object) -> str:
    text = str(name or "").replace("\ufeff", "").strip().lower()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^a-z0-9_]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_") or "unnamed"


def column_key(name: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def find_column(df: pd.DataFrame, logical_name: str | Iterable[str]) -> str | None:
    if isinstance(logical_name, str):
        candidates = COLUMN_ALIASES.get(logical_name, [logical_name])
    else:
        candidates = list(logical_name)
    available = {column_key(col): col for col in df.columns}
    for candidate in candidates:
        match = available.get(column_key(candidate))
        if match is not None:
            return match
    return None


def read_csv_auto(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, sep=None, engine="python", encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
    else:
        if last_error is not None:
            raise last_error
        raise ValueError(f"Could not read CSV: {path}")

    df = df.drop(columns=[c for c in df.columns if str(c).lower().startswith("unnamed")], errors="ignore")
    df = df.dropna(axis=1, how="all")
    df.columns = [normalise_column_name(c) for c in df.columns]
    return df.mask(df.isin(MISSING_VALUES))


def parse_time_to_seconds(value: object) -> float:
    if value is None or pd.isna(value):
        return float("nan")
    if isinstance(value, (int, float, np.number)):
        return float(value)

    text = str(value).strip().replace(",", ".")
    if not text or text in MISSING_VALUES:
        return float("nan")
    text = text.lstrip("+")

    if ":" in text:
        parts = text.split(":")
        if len(parts) == 2:
            try:
                minutes = float(parts[0])
                seconds = float(parts[1])
                return minutes * 60.0 + seconds
            except ValueError:
                return float("nan")
        if len(parts) == 3:
            try:
                hours = float(parts[0])
                minutes = float(parts[1])
                seconds = float(parts[2])
                return hours * 3600.0 + minutes * 60.0 + seconds
            except ValueError:
                return float("nan")

    try:
        return float(text)
    except ValueError:
        return float("nan")


def parse_numeric_value(value: object) -> float:
    if value is None or pd.isna(value):
        return float("nan")
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    if not text or text in MISSING_VALUES:
        return float("nan")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not match:
        return float("nan")
    try:
        return float(match.group(0))
    except ValueError:
        return float("nan")


def seconds_to_lap_time(seconds: object) -> str:
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return ""
    if pd.isna(value):
        return ""
    minutes, rem = divmod(value, 60.0)
    return f"{int(minutes)}:{rem:06.3f}"


def _series_or_na(df: pd.DataFrame, col: str | None) -> pd.Series:
    if col and col in df.columns:
        return df[col]
    return pd.Series(pd.NA, index=df.index, dtype="object")


def _text_series(df: pd.DataFrame, col: str | None) -> pd.Series:
    series = _series_or_na(df, col).astype("string").str.strip()
    return series.replace({value: pd.NA for value in MISSING_VALUES})


def _time_series(df: pd.DataFrame, col: str | None) -> pd.Series:
    return _series_or_na(df, col).apply(parse_time_to_seconds)


def _numeric_series(df: pd.DataFrame, col: str | None) -> pd.Series:
    return _series_or_na(df, col).apply(parse_numeric_value)


def _clean_key_series(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    text = text.replace({value: pd.NA for value in MISSING_VALUES})
    numeric = pd.to_numeric(text, errors="coerce")
    int_like = numeric.notna() & ((numeric - np.floor(numeric)).abs() < 1e-9)
    if int_like.any():
        int_values = numeric.round().astype("Int64").astype("string")
        text = text.mask(int_like, int_values)
    return text.replace({value: pd.NA for value in MISSING_VALUES})


def _pick_mode(series: pd.Series):
    cleaned = series.dropna().astype(str).str.strip()
    cleaned = cleaned[~cleaned.isin(MISSING_VALUES)]
    if cleaned.empty:
        return pd.NA
    return cleaned.value_counts().index[0]


def discover_session_folders(timing_folder: str | Path) -> list[Path]:
    root = Path(timing_folder).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Timing folder not found: {root}")
    parents = {path.parent for path in root.rglob("23_Analysis_*.csv")}
    return sorted(parents, key=lambda path: str(path).lower())


def filter_session_folders(
    timing_root: Path,
    session_dirs: list[Path],
    session_filters: Iterable[str] | None,
) -> list[Path]:
    filters = [str(value).strip().lower() for value in (session_filters or []) if str(value).strip()]
    if not filters:
        return session_dirs

    selected: list[Path] = []
    for session_dir in session_dirs:
        rel = _relative_session_name(timing_root, session_dir).lower()
        name = session_dir.name.lower()
        if any(token == rel or token == name or token in rel or token in name for token in filters):
            selected.append(session_dir)
    return selected


def _first_match(folder: Path, pattern: str, warnings: list[str]) -> Path | None:
    matches = sorted(folder.glob(pattern), key=lambda path: path.name.lower())
    if not matches:
        return None
    if len(matches) > 1:
        warnings.append(f"{folder.name}: multiple files match {pattern}; using {matches[0].name}")
    return matches[0]


def detect_session_files(session_dir: str | Path, warnings: list[str] | None = None) -> SessionFiles:
    session_dir = Path(session_dir)
    warnings = warnings if warnings is not None else []
    return SessionFiles(
        session_dir=session_dir,
        analysis=_first_match(session_dir, "23_Analysis_*.csv", warnings),
        classification=_first_match(session_dir, "03_Classification_*.csv", warnings),
        weather=_first_match(session_dir, "26_Weather_*.csv", warnings),
        track_limits=_first_match(session_dir, "99_TrackLimits_*.csv", warnings),
    )


def load_team_mapping(path: str | Path) -> pd.DataFrame:
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(
            f"Team config not found: {path}. Create it from config/team_drivers.example.csv."
        )

    mapping = read_csv_auto(path)
    for col in TEAM_CONFIG_COLUMNS:
        if col not in mapping.columns:
            mapping[col] = pd.NA
    mapping = mapping[TEAM_CONFIG_COLUMNS].copy()
    mapping["car_number"] = _clean_key_series(mapping["car_number"])
    for col in ["driver_code", "wintax_driver", "timing_driver", "team"]:
        mapping[col] = mapping[col].astype("string").str.strip().replace({value: pd.NA for value in MISSING_VALUES})
    return mapping.dropna(subset=["car_number"]).drop_duplicates(subset=["car_number"], keep="last")


def _classification_profile(df_class: pd.DataFrame | None) -> pd.DataFrame:
    if df_class is None or df_class.empty:
        return pd.DataFrame(columns=["car_number", "driver_classification", "team_classification"])

    car_col = find_column(df_class, ["number", "nr", "no", "car_number"])
    if not car_col:
        return pd.DataFrame(columns=["car_number", "driver_classification", "team_classification"])

    first_col = find_column(df_class, "driver_first")
    second_col = find_column(df_class, "driver_second")
    driver_col = find_column(df_class, "driver")
    team_col = find_column(df_class, "team")

    profile = pd.DataFrame(index=df_class.index)
    profile["car_number"] = _clean_key_series(df_class[car_col])
    if first_col or second_col:
        first = _text_series(df_class, first_col).fillna("")
        second = _text_series(df_class, second_col).fillna("")
        driver = (first + " " + second).astype("string").str.strip()
        profile["driver_classification"] = driver.replace({"": pd.NA})
    else:
        profile["driver_classification"] = _text_series(df_class, driver_col)
    profile["team_classification"] = _text_series(df_class, team_col)
    profile = profile.dropna(subset=["car_number"])
    if profile.empty:
        return pd.DataFrame(columns=["car_number", "driver_classification", "team_classification"])

    return (
        profile.groupby("car_number", as_index=False)
        .agg(
            driver_classification=("driver_classification", _pick_mode),
            team_classification=("team_classification", _pick_mode),
        )
    )


def normalise_track_limits(df_track_limits: pd.DataFrame | None) -> pd.DataFrame:
    if df_track_limits is None or df_track_limits.empty:
        return pd.DataFrame(columns=["car_number", "_lap_key", "track_limits_count"])

    car_col = find_column(df_track_limits, ["nr", "number", "no", "car_number"])
    lap_col = find_column(df_track_limits, "lap")
    if not car_col or not lap_col:
        return pd.DataFrame(columns=["car_number", "_lap_key", "track_limits_count"])

    tl = pd.DataFrame(
        {
            "car_number": _clean_key_series(df_track_limits[car_col]),
            "_lap_key": _clean_key_series(df_track_limits[lap_col]),
        }
    ).dropna(subset=["car_number", "_lap_key"])
    if tl.empty:
        return pd.DataFrame(columns=["car_number", "_lap_key", "track_limits_count"])

    return (
        tl.groupby(["car_number", "_lap_key"])
        .size()
        .reset_index(name="track_limits_count")
    )


def _relative_session_name(root: Path, session_dir: Path) -> str:
    try:
        rel = session_dir.relative_to(root)
    except ValueError:
        return session_dir.name
    rel_text = rel.as_posix()
    return session_dir.name if rel_text == "." else rel_text


def _source_session_label(analysis_path: Path) -> str:
    stem = analysis_path.stem
    return re.sub(r"^23_Analysis_?", "", stem, flags=re.IGNORECASE).strip() or stem


def normalise_analysis_laps(
    df_analysis: pd.DataFrame,
    *,
    event: str,
    session: str,
    source_path: Path,
    classification: pd.DataFrame | None = None,
    warnings: list[str] | None = None,
) -> pd.DataFrame:
    warnings = warnings if warnings is not None else []
    if df_analysis.empty:
        return _empty_output_frame()

    car_col = find_column(df_analysis, ["number", "nr", "no", "car_number", "driver_number"])
    if not car_col:
        warnings.append(f"{session}: missing car number column in {source_path.name}; session skipped")
        return _empty_output_frame()

    lap_col = find_column(df_analysis, "lap")
    lap_time_col = find_column(df_analysis, "lap_time")
    s1_col = find_column(df_analysis, "s1")
    s2_col = find_column(df_analysis, "s2")
    s3_col = find_column(df_analysis, "s3")
    top_speed_col = find_column(df_analysis, "top_speed")
    avg_speed_col = find_column(df_analysis, "avg_speed")
    hour_col = find_column(df_analysis, "hour")
    elapsed_col = find_column(df_analysis, "elapsed")
    driver_col = find_column(df_analysis, "driver")
    team_col = find_column(df_analysis, "team")
    flag_col = find_column(df_analysis, "flag_at_fl")

    for logical, col in [
        ("lap", lap_col),
        ("lap_time", lap_time_col),
        ("s1", s1_col),
        ("s2", s2_col),
        ("s3", s3_col),
        ("top_speed", top_speed_col or avg_speed_col),
        ("hour/elapsed", hour_col or elapsed_col),
        ("flag_at_fl", flag_col),
    ]:
        if not col:
            warnings.append(f"{session}: missing {logical} column in {source_path.name}; filled with NaN")

    lap_raw = _series_or_na(df_analysis, lap_col)
    lap_numeric = pd.to_numeric(lap_raw, errors="coerce")
    hour_raw = _text_series(df_analysis, hour_col if hour_col else elapsed_col)
    timestamp_s = hour_raw.apply(parse_time_to_seconds)

    top_speed = _numeric_series(df_analysis, top_speed_col)
    if top_speed.isna().all() and avg_speed_col:
        top_speed = _numeric_series(df_analysis, avg_speed_col)

    laps = pd.DataFrame(
        {
            "event": event,
            "session": session,
            "session_label": _source_session_label(source_path),
            "car_number": _clean_key_series(df_analysis[car_col]),
            "driver": _text_series(df_analysis, driver_col),
            "team": _text_series(df_analysis, team_col),
            "lap": lap_numeric,
            "_lap_key": _clean_key_series(lap_raw),
            "lap_time_s": _time_series(df_analysis, lap_time_col),
            "s1_s": _time_series(df_analysis, s1_col),
            "s2_s": _time_series(df_analysis, s2_col),
            "s3_s": _time_series(df_analysis, s3_col),
            "top_speed": top_speed,
            "hour": hour_raw,
            "_timestamp_s": timestamp_s,
            "flag_at_fl": _text_series(df_analysis, flag_col),
            "source_file": source_path.name,
            "source_path": str(source_path),
        }
    )
    laps["lap_time"] = _text_series(df_analysis, lap_time_col)
    laps.loc[laps["lap_time"].isna(), "lap_time"] = laps.loc[laps["lap_time"].isna(), "lap_time_s"].apply(seconds_to_lap_time)
    laps = laps.dropna(subset=["car_number"])

    profile = _classification_profile(classification)
    if not profile.empty:
        laps = laps.merge(profile, on="car_number", how="left")
        laps["driver"] = laps["driver"].fillna(laps["driver_classification"])
        laps["team"] = laps["team"].fillna(laps["team_classification"])
        laps = laps.drop(columns=["driver_classification", "team_classification"], errors="ignore")

    return laps.reset_index(drop=True)


def compute_global_context(laps: pd.DataFrame) -> pd.DataFrame:
    if laps.empty:
        return _empty_output_frame()

    df = laps.copy()
    group_cols = ["event", "session"]
    for col in ["lap_time_s", "s1_s", "s2_s", "s3_s", "top_speed", "_timestamp_s"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    best_lap = df.groupby(group_cols)["lap_time_s"].transform("min")
    df["gap_to_best_s"] = df["lap_time_s"] - best_lap

    for source, target in [
        ("s1_s", "s1_gap_to_best_s"),
        ("s2_s", "s2_gap_to_best_s"),
        ("s3_s", "s3_gap_to_best_s"),
    ]:
        best_sector = df.groupby(group_cols)[source].transform("min")
        df[target] = df[source] - best_sector

    df["top_speed_rank"] = df.groupby(group_cols)["top_speed"].rank(method="min", ascending=False)
    df.loc[df["top_speed"].isna(), "top_speed_rank"] = pd.NA
    df["top_speed_rank"] = df["top_speed_rank"].astype("Int64")

    df["gap_ahead_s"] = np.nan
    for target in ["gap_ahead_s1_s", "gap_ahead_s2_s", "gap_ahead_s3_s"]:
        df[target] = np.nan

    for _, idx in df.groupby(group_cols).groups.items():
        session_df = df.loc[idx].dropna(subset=["_timestamp_s"]).sort_values("_timestamp_s")
        if session_df.empty:
            continue
        gap = session_df["_timestamp_s"].diff()
        same_car = session_df["car_number"].eq(session_df["car_number"].shift())
        gap = gap.where((gap >= 0) & (~same_car))
        df.loc[session_df.index, "gap_ahead_s"] = gap

        sector_times = pd.DataFrame(index=df.loc[idx].index)
        sector_times["car_number"] = df.loc[idx, "car_number"]
        sector_times["s1_crossing_s"] = (
            df.loc[idx, "_timestamp_s"] - df.loc[idx, "s3_s"] - df.loc[idx, "s2_s"]
        )
        sector_times["s2_crossing_s"] = df.loc[idx, "_timestamp_s"] - df.loc[idx, "s3_s"]
        sector_times["s3_crossing_s"] = df.loc[idx, "_timestamp_s"]
        for crossing_col, target_col in [
            ("s1_crossing_s", "gap_ahead_s1_s"),
            ("s2_crossing_s", "gap_ahead_s2_s"),
            ("s3_crossing_s", "gap_ahead_s3_s"),
        ]:
            crossing_df = sector_times.dropna(subset=[crossing_col]).sort_values(crossing_col)
            if crossing_df.empty:
                continue
            sector_gap = crossing_df[crossing_col].diff()
            same_car_sector = crossing_df["car_number"].eq(crossing_df["car_number"].shift())
            sector_gap = sector_gap.where((sector_gap >= 0) & (~same_car_sector))
            df.loc[crossing_df.index, target_col] = sector_gap

    speed_ref = df.groupby(group_cols)["top_speed"].transform("median")
    session_has_speed = df.groupby(group_cols)["top_speed"].transform(lambda series: series.notna().any())
    speed_ok = (~session_has_speed) | (df["top_speed"].notna() & (speed_ref.isna() | (df["top_speed"] >= speed_ref)))
    df["slipstream_flag"] = df["gap_ahead_s"].between(0.2, 2.5, inclusive="both") & speed_ok
    return df


def load_session_context(
    timing_root: Path,
    session_dir: Path,
    *,
    event: str,
    warnings: list[str],
) -> tuple[pd.DataFrame, bool]:
    files = detect_session_files(session_dir, warnings)
    session = _relative_session_name(timing_root, session_dir)
    if files.analysis is None:
        warnings.append(f"{session}: missing 23_Analysis_*.csv; session skipped")
        return _empty_output_frame(), False

    try:
        analysis = read_csv_auto(files.analysis)
    except Exception as exc:
        warnings.append(f"{session}: could not read {files.analysis.name}: {exc}")
        return _empty_output_frame(), False

    classification = None
    if files.classification is not None:
        try:
            classification = read_csv_auto(files.classification)
        except Exception as exc:
            warnings.append(f"{session}: could not read {files.classification.name}: {exc}")

    if files.weather is not None:
        try:
            read_csv_auto(files.weather)
        except Exception as exc:
            warnings.append(f"{session}: could not read {files.weather.name}: {exc}")

    laps = normalise_analysis_laps(
        analysis,
        event=event,
        session=session,
        source_path=files.analysis,
        classification=classification,
        warnings=warnings,
    )
    if laps.empty:
        return laps, False

    if files.track_limits is not None:
        try:
            tl_counts = normalise_track_limits(read_csv_auto(files.track_limits))
        except Exception as exc:
            warnings.append(f"{session}: could not read {files.track_limits.name}: {exc}")
            tl_counts = pd.DataFrame(columns=["car_number", "_lap_key", "track_limits_count"])
        if not tl_counts.empty:
            laps = laps.merge(tl_counts, on=["car_number", "_lap_key"], how="left")
            laps["track_limits_count"] = laps["track_limits_count"].fillna(0).astype("Int64")
        else:
            laps["track_limits_count"] = 0
    else:
        laps["track_limits_count"] = pd.NA

    return compute_global_context(laps), True


def build_global_timing_context(
    timing_folder: str | Path,
    session_filters: Iterable[str] | None = None,
    event_name: str | None = None,
) -> TimingContextResult:
    timing_root = Path(timing_folder).expanduser().resolve()
    warnings: list[str] = []
    session_dirs = discover_session_folders(timing_root)
    if not session_dirs:
        warnings.append(f"No 23_Analysis_*.csv files found below {timing_root}")
        return TimingContextResult(_empty_output_frame(), sessions_seen=0, warnings=warnings)

    session_dirs = filter_session_folders(timing_root, session_dirs, session_filters)
    if not session_dirs:
        warnings.append(f"No sessions matched filters: {', '.join(session_filters or [])}")
        return TimingContextResult(_empty_output_frame(), sessions_seen=0, warnings=warnings)

    event = str(event_name).strip() if event_name else timing_root.name
    frames: list[pd.DataFrame] = []
    sessions_processed = 0
    for session_dir in session_dirs:
        session_df, processed = load_session_context(timing_root, session_dir, event=event, warnings=warnings)
        if processed:
            sessions_processed += 1
        if not session_df.empty:
            frames.append(session_df)

    df = pd.concat(frames, ignore_index=True, sort=False) if frames else _empty_output_frame()
    return TimingContextResult(
        dataframe=df,
        sessions_processed=sessions_processed,
        sessions_seen=len(session_dirs),
        warnings=warnings,
    )


def filter_own_cars(global_context: pd.DataFrame, team_mapping: pd.DataFrame) -> pd.DataFrame:
    if global_context.empty:
        return _empty_output_frame()

    own_numbers = set(team_mapping["car_number"].dropna().astype(str))
    own = global_context[global_context["car_number"].astype(str).isin(own_numbers)].copy()
    if own.empty:
        return _format_output(own)

    mapping = team_mapping.copy()
    own = own.merge(mapping, on="car_number", how="left", suffixes=("", "_mapping"))

    if "team_mapping" in own.columns:
        own["team"] = own["team_mapping"].fillna(own.get("team"))
        own = own.drop(columns=["team_mapping"])

    own["driver_code"] = own["driver_code"].fillna(own["timing_driver"]).fillna(own["driver"])
    own["wintax_driver"] = own["wintax_driver"].fillna(own["driver"])
    own["timing_driver"] = own["timing_driver"].fillna(own["driver_code"]).fillna(own["driver"])
    return _format_output(own)


def build_own_timing_context(
    timing_folder: str | Path,
    team_config: str | Path,
    session_filters: Iterable[str] | None = None,
    event_name: str | None = None,
) -> TimingContextResult:
    mapping = load_team_mapping(team_config)
    result = build_global_timing_context(
        timing_folder,
        session_filters=session_filters,
        event_name=event_name,
    )
    own = filter_own_cars(result.dataframe, mapping)
    result.dataframe = own
    result.cars_found = _sort_car_numbers(own["car_number"].dropna().astype(str).unique().tolist()) if not own.empty else []
    return result


def save_timing_context(df: pd.DataFrame, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _format_output(df).to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def load_timing_context(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return _empty_output_frame()
    return pd.read_csv(path, encoding="utf-8")


def _sort_car_numbers(values: Iterable[str]) -> list[str]:
    def key(value: str):
        text = str(value)
        try:
            return (0, int(text), text)
        except ValueError:
            return (1, 9999, text)

    return sorted([str(v) for v in values], key=key)


def _format_output(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in OUTPUT_COLUMNS + EXTRA_OUTPUT_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA

    if "lap" in out.columns:
        out["lap"] = pd.to_numeric(out["lap"], errors="coerce").astype("Int64")
    if "top_speed_rank" in out.columns:
        out["top_speed_rank"] = pd.to_numeric(out["top_speed_rank"], errors="coerce").astype("Int64")
    if "track_limits_count" in out.columns:
        out["track_limits_count"] = pd.to_numeric(out["track_limits_count"], errors="coerce").astype("Int64")

    for col in [
        "lap_time_s",
        "s1_s",
        "s2_s",
        "s3_s",
        "gap_to_best_s",
        "s1_gap_to_best_s",
        "s2_gap_to_best_s",
        "s3_gap_to_best_s",
        "gap_ahead_s",
        "gap_ahead_s1_s",
        "gap_ahead_s2_s",
        "gap_ahead_s3_s",
    ]:
        out[col] = pd.to_numeric(out[col], errors="coerce").round(3)
    out["top_speed"] = pd.to_numeric(out["top_speed"], errors="coerce").round(1)
    out["slipstream_flag"] = out["slipstream_flag"].fillna(False).astype(bool)

    sort_cols = [col for col in ["event", "session", "car_number", "lap"] if col in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    columns = OUTPUT_COLUMNS + [col for col in EXTRA_OUTPUT_COLUMNS if col in out.columns]
    return out[columns]


def _empty_output_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=OUTPUT_COLUMNS + EXTRA_OUTPUT_COLUMNS)
