from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from libs.timing_context import build_own_timing_context, save_timing_context  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build own_timing_context.csv from Alkamel timing folders."
    )
    parser.add_argument(
        "--timing-folder",
        required=True,
        help="Event timing folder, e.g. E:/Racing Projects/Timing Analysis/Data/2026/F4_26R02POR",
    )
    parser.add_argument(
        "--team-config",
        default=str(PROJECT_ROOT / "config" / "team_drivers.csv"),
        help="CSV with car_number, driver_code, wintax_driver, timing_driver, team.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "timing_context" / "own_timing_context.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--sessions",
        nargs="+",
        default=None,
        help="Optional session folder filters. Examples: --sessions 02_Q2 or --sessions Q2.",
    )
    parser.add_argument(
        "--event-name",
        default=None,
        help="Optional event label written to the CSV, useful when timing and WinTAX folders use different names.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = build_own_timing_context(
            args.timing_folder,
            args.team_config,
            session_filters=args.sessions,
            event_name=args.event_name,
        )
        output_path = save_timing_context(result.dataframe, args.output)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("Timing context generated")
    print(f"  output: {output_path}")
    print(f"  sessions found: {result.sessions_seen}")
    print(f"  sessions processed: {result.sessions_processed}")
    print(f"  rows generated: {len(result.dataframe)}")
    print(f"  cars found: {', '.join(result.cars_found) if result.cars_found else '-'}")

    if result.warnings:
        print("  warnings:")
        for warning in result.warnings:
            print(f"    - {warning}")
    else:
        print("  warnings: -")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
