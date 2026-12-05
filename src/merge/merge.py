"""Stage 5 - join detections with camera metadata, hourly weather, holidays, and Traffy complaints."""
import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config import (
    ANALYTICS,
    CAMERA_METADATA,
    CAMERA_METADATA_PUBLIC,
    DETECTIONS_YOLO11M,
    HOLIDAYS,
    TRAFFY_FEATURES,
    WEATHER,
)


def merge_data(
    detections: pd.DataFrame,
    cameras: pd.DataFrame | None = None,
    weather: pd.DataFrame | None = None,
    holidays: pd.DataFrame | None = None,
    traffy: pd.DataFrame | None = None,
) -> pd.DataFrame:
    required = {"camera_id", "timestamp", "vehicle_count"}
    missing = required - set(detections.columns)
    if missing:
        raise ValueError(f"Detections are missing columns: {', '.join(sorted(missing))}")

    result = detections.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
    result = result.dropna(subset=["timestamp"])
    result["date"] = result["timestamp"].dt.date.astype(str)
    result["hour"] = result["timestamp"].dt.hour
    result["is_weekend"] = result["timestamp"].dt.dayofweek >= 5

    if cameras is not None and not cameras.empty:
        if "camera_id" not in cameras:
            raise ValueError("Camera metadata must contain camera_id.")
        if cameras["camera_id"].duplicated().any():
            raise ValueError("Camera metadata must have at most one row per camera_id.")
        cameras = cameras.loc[
            :, [column for column in cameras.columns if column.casefold() != "ip_address"]
        ]
        result = result.merge(cameras, on="camera_id", how="left", validate="many_to_one")

    if weather is not None and not weather.empty:
        required_weather = {"camera_id", "timestamp", "precipitation_mm"}
        missing = required_weather - set(weather.columns)
        if missing:
            raise ValueError(f"Weather data is missing columns: {', '.join(sorted(missing))}")
        hourly = weather.copy()
        hourly["timestamp"] = pd.to_datetime(hourly["timestamp"], errors="coerce").dt.floor("h")
        hourly = hourly.dropna(subset=["timestamp"])
        if hourly.duplicated(["camera_id", "timestamp"]).any():
            raise ValueError("Weather data has duplicate camera/hour rows.")
        result["_weather_hour"] = result["timestamp"].dt.floor("h")
        weather_columns = ["camera_id", "timestamp", "precipitation_mm"]
        weather_columns.extend(
            column
            for column in ("temperature_c", "pm2_5_ug_m3", "pm10_ug_m3")
            if column in hourly
        )
        result = result.merge(
            hourly[weather_columns],
            left_on=["camera_id", "_weather_hour"],
            right_on=["camera_id", "timestamp"],
            how="left",
            validate="many_to_one",
            suffixes=("", "_weather"),
        ).drop(columns=["timestamp_weather", "_weather_hour"], errors="ignore")

    if holidays is not None and not holidays.empty:
        required_holidays = {"date", "holiday_name"}
        missing = required_holidays - set(holidays.columns)
        if missing:
            raise ValueError(f"Holiday data is missing columns: {', '.join(sorted(missing))}")
        if holidays["date"].duplicated().any():
            raise ValueError("Holiday data must have at most one row per date.")
        result = result.merge(holidays, on="date", how="left", validate="many_to_one")
    else:
        result["holiday_name"] = pd.NA
    result["is_holiday"] = result["holiday_name"].notna()

    if traffy is not None and not traffy.empty:
        if "camera_id" not in traffy:
            raise ValueError("Traffy camera features must contain camera_id.")
        if traffy["camera_id"].duplicated().any():
            raise ValueError("Traffy camera features must have at most one row per camera_id.")
        feature_columns = [column for column in traffy.columns if column.startswith("traffy_")]
        result = result.merge(
            traffy[["camera_id", *feature_columns]], on="camera_id", how="left", validate="many_to_one"
        )
    return result


def _read_optional(path: Path):
    if not path.is_file():
        print(f"INFO: optional input not found, skipping: {path}")
        return None
    return pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, default=DETECTIONS_YOLO11M)
    parser.add_argument("--cameras", type=Path, default=None,
                        help=f"camera CSV (default: {CAMERA_METADATA.name}, else {CAMERA_METADATA_PUBLIC.name})")
    parser.add_argument("--weather", type=Path, default=WEATHER)
    parser.add_argument("--holidays", type=Path, default=HOLIDAYS)
    parser.add_argument("--traffy", type=Path, default=TRAFFY_FEATURES)
    parser.add_argument("--output", type=Path, default=ANALYTICS)
    args = parser.parse_args()
    if not args.detections.is_file():
        sys.exit(f"Detections not found: {args.detections}. Run `make detect` first.")
    cameras_path = args.cameras
    if cameras_path is None:
        cameras_path = CAMERA_METADATA if CAMERA_METADATA.is_file() else CAMERA_METADATA_PUBLIC
        print(f"INFO: camera metadata from {cameras_path.name}")
    merged = merge_data(
        pd.read_csv(args.detections),
        _read_optional(cameras_path),
        _read_optional(args.weather),
        _read_optional(args.holidays),
        _read_optional(args.traffy),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)
    print(f"wrote {len(merged)} rows to {args.output}")


if __name__ == "__main__":
    main()
