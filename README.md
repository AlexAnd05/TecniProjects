# WinTAX Report Analysis - Emergency Rebuild

Streamlit MVP to read WinTAX report CSV exports and build repeatable dashboards for:

- Performance
- Systems
- Warm Up
- Driver Metrics

The app is designed around a `Reports/` folder with this structure:

```text
EventRoot/
└─ Reports/
   ├─ Performance/<Session>/*.csv
   ├─ Systems/<Session>/*.csv
   ├─ Warm Up/<Session>/*.csv
   └─ Driver Metrics/<Session>/*.csv
```

## Run

```powershell
cd "path\to\report_analysis_rebuild"
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks venv activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\activate
```

## Presets

This version includes external presets in:

```text
presets/
├─ performance.json
├─ systems.json
├─ warmup.json
└─ driver_metrics.json
```

Each preset defines fixed sections and plots that will appear every time you load a compatible event. The app checks whether the expected channels exist in the current event and shows missing channels in the `Preset channel audit` expander instead of crashing.

Example preset section:

```json
{
  "title": "Cooling",
  "plots": [
    {
      "type": "line",
      "title": "Water temperature vs lap",
      "x": "Lap",
      "y": ["tWater_Min", "tWater_Avg", "tWater_Max"]
    }
  ]
}
```

Supported plot types:

- `best_laps`
- `lap_time`
- `line`
- `box`
- `scatter`
- `heatmap`
- `data_check`

## Smoke test

```powershell
python smoke_test.py "path\to\EventRoot"
```

## Timing context

This project can generate an independent timing context CSV from Alkamel timing exports before any visual dashboard merge with Timing Analysis.

1. Create your team mapping from the example:

```powershell
copy config\team_drivers.example.csv config\team_drivers.csv
```

2. Build the context:

```powershell
python scripts\build_timing_context.py --timing-folder "E:\Racing Projects\Timing Analysis\Data\2026\F4_26R02POR" --team-config "config\team_drivers.csv" --output "timing_context\own_timing_context.csv"
```

Use `--sessions` to build only one or more timing sessions:

```powershell
py scripts\build_timing_context.py --timing-folder "E:\Racing Projects\Timing Analysis\Data\2026\F4_26R03MOT" --sessions Q2 --event-name F4_26R03ARA --team-config "config\team_drivers.csv" --output "timing_context\F4_26R03ARA_Q2_own_timing_context.csv"
```

The session filter accepts exact folder names such as `02_Q2` or partial text such as `Q2`.
Use `--event-name` when the timing folder and WinTAX report folder use different event labels.

The script reads every session folder with `23_Analysis_*.csv`, uses optional `03_Classification_*.csv`, `26_Weather_*.csv`, and `99_TrackLimits_*.csv` when available, computes the global field context first, then filters to the cars in the team mapping.

Generated columns include:

- `event`, `session`, `car_number`, `driver_code`, `wintax_driver`, `timing_driver`
- `lap`, `lap_time_s`, `lap_time`, `s1_s`, `s2_s`, `s3_s`, `top_speed`
- `gap_to_best_s`, `s1_gap_to_best_s`, `s2_gap_to_best_s`, `s3_gap_to_best_s`
- `gap_ahead_s`, `gap_ahead_s1_s`, `gap_ahead_s2_s`, `gap_ahead_s3_s`
- `slipstream_flag`, `top_speed_rank`, `flag_at_fl`
- `track_limits_count`, `source_file`

The Streamlit app has a lightweight `Timing Context` page that detects `timing_context/own_timing_context.csv`, shows the table, offers a download, and plots lap time, gap to best, top speed, and gap ahead versus lap.
That page can also build a CSV from a raw Alkamel timing event folder such as `E:\Racing Projects\Timing Analysis\Data\2026\F4_26R03MOT`; use the generated CSV path for viewing/correlation, not the raw folder path.

When a timing context CSV is selected, the WinTAX area pages are enriched with `Timing_*` columns where the join matches `Event + SessionFolder + DriverCode + Lap`. Useful columns in Systems/Performance include:

- `Timing_GapAhead_s`
- `Timing_GapAhead_S1_s`
- `Timing_GapAhead_S2_s`
- `Timing_GapAhead_S3_s`
- `Timing_GapBand`
- `Timing_SlipstreamFlag`
- `Timing_TopSpeed`
- `Timing_GapToBest_s`
- `Timing_TrackLimits`
- `Timing_FlagAtFL`

Future WinTAX correlation should join on:

```text
session + car_number/driver mapping + lap
```

## Timing context smoke test

```powershell
python smoke_test_timing_context.py
```

If the default sample folder exists at `E:\Racing Projects\Timing Analysis\Data\2026\F4_26R02POR`, the smoke test runs the builder, validates that a CSV is created, and checks the minimum columns.

## Current notes

- The loader is defensive against WinTAX-style metadata rows and two-row headers.
- It creates canonical columns such as `Driver`, `Lap`, `LapMarker`, `LapTime_s`, `SessionFolder`, `Area`, and `SourceFile`.
- `Driver Metrics` is supported, but it will only populate when that folder exists in the loaded event.
