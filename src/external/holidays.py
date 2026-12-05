"""Generate a Thai public-holiday calendar for years in the detection data."""
import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config import DETECTIONS_YOLO11M, HOLIDAYS


def build_calendar(detections: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" not in detections:
        raise ValueError("Detections must contain a timestamp column.")
    dates = pd.to_datetime(detections["timestamp"], errors="coerce").dropna()
    if dates.empty:
        raise ValueError("No valid timestamps found in detections.")
    try:
        import holidays
    except ImportError as exc:
        raise RuntimeError("The `holidays` package is required; install it with `pip install -r requirements.txt`.") from exc

    calendar = holidays.country_holidays("TH", years=range(dates.min().year, dates.max().year + 1))
    return pd.DataFrame(
        [{"date": date.isoformat(), "holiday_name": name} for date, name in sorted(calendar.items())],
        columns=["date", "holiday_name"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, default=DETECTIONS_YOLO11M)
    parser.add_argument("--output", type=Path, default=HOLIDAYS)
    args = parser.parse_args()
    if not args.detections.is_file():
        sys.exit(f"Detections not found: {args.detections}. Run `make detect` first.")
    calendar = build_calendar(pd.read_csv(args.detections))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    calendar.to_csv(args.output, index=False)
    print(f"wrote {len(calendar)} Thai holidays to {args.output}")


if __name__ == "__main__":
    main()
