from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from libs.timing_context import OUTPUT_COLUMNS


DEFAULT_TIMING_FOLDER = Path(r"E:\Racing Projects\Timing Analysis\Data\2026\F4_26R02POR")


def main() -> int:
    project_root = Path(__file__).resolve().parent
    timing_folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TIMING_FOLDER
    if not timing_folder.exists():
        print(f"SKIP: sample timing folder not found: {timing_folder}")
        return 0

    default_config = project_root / "config" / "team_drivers.csv"
    example_config = project_root / "config" / "team_drivers.example.csv"
    team_config = Path(sys.argv[2]) if len(sys.argv) > 2 else (default_config if default_config.exists() else example_config)
    if not team_config.exists():
        print(f"ERROR: team config not found: {team_config}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "own_timing_context.csv"
        cmd = [
            sys.executable,
            str(project_root / "scripts" / "build_timing_context.py"),
            "--timing-folder",
            str(timing_folder),
            "--team-config",
            str(team_config),
            "--output",
            str(output),
        ]
        completed = subprocess.run(cmd, capture_output=True, text=True)
        if completed.stdout:
            print(completed.stdout)
        if completed.returncode != 0:
            if completed.stderr:
                print(completed.stderr, file=sys.stderr)
            return completed.returncode

        if not output.exists():
            print(f"ERROR: output CSV was not created: {output}", file=sys.stderr)
            return 1

        df = pd.read_csv(output)
        missing = [col for col in OUTPUT_COLUMNS if col not in df.columns]
        if missing:
            print(f"ERROR: output is missing columns: {missing}", file=sys.stderr)
            return 1

        print(f"OK: generated {len(df)} rows with {len(df.columns)} columns at {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
