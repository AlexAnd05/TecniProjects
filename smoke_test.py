from pathlib import Path

from libs.io_utils import combine_loaded_reports, load_event_reports
from libs.KPI_builder import build_best_lap_table, build_session_summary


def main(event_root: str):
    reports = load_event_reports(Path(event_root))
    for area, df in reports.items():
        print(f"{area:15s}: rows={len(df):5d}, cols={len(df.columns):4d}")
    all_df = combine_loaded_reports(reports)
    print(f"Combined       : rows={len(all_df):5d}, cols={len(all_df.columns):4d}")
    best = build_best_lap_table(reports.get("Performance"))
    print("\nBest laps preview:")
    print(best.head(10).to_string(index=False))
    summary = build_session_summary(all_df)
    print("\nSummary preview:")
    print(summary.head(10).to_string(index=False))


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python smoke_test.py <EventRoot>")
    main(sys.argv[1])
