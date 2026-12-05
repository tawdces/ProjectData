"""Fetch hourly Open-Meteo historical weather for camera coordinates."""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from src.config import CAMERA_METADATA, DETECTIONS_YOLO11M, TIMEZONE, WEATHER

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def fetch_weather(detections: pd.DataFrame, cameras: pd.DataFrame, session=requests):
    required_camera = {"camera_id", "latitude", "longitude"}
    missing = required_camera - set(cameras.columns)
    if missing:
        raise ValueError(f"Camera metadata is missing columns: {', '.join(sorted(missing))}")
    required_detection = {"camera_id", "timestamp"}
    missing = required_detection - set(detections.columns)
    if missing:
        raise ValueError(f"Detections are missing columns: {', '.join(sorted(missing))}")
    if detections.empty:
        return pd.DataFrame(
            columns=[
                "camera_id",
                "timestamp",
                "temperature_c",
                "precipitation_mm",
                "pm2_5_ug_m3",
                "pm10_ug_m3",
            ]
        )

    times = pd.to_datetime(detections["timestamp"], errors="coerce").dropna()
    if times.empty:
        raise ValueError("No valid detection timestamps are available for weather retrieval.")
    start_date = times.min().date().isoformat()
    end_date = times.max().date().isoformat()
    camera_rows = cameras.drop_duplicates("camera_id").set_index("camera_id")
    outputs = []
    missing_cameras = []

    for camera_id in detections["camera_id"].dropna().unique():
        if camera_id not in camera_rows.index:
            missing_cameras.append(camera_id)
            continue
        camera = camera_rows.loc[camera_id]
        if pd.isna(camera["latitude"]) or pd.isna(camera["longitude"]):
            missing_cameras.append(camera_id)
            continue
        response = session.get(
            ARCHIVE_URL,
            params={
                "latitude": float(camera["latitude"]),
                "longitude": float(camera["longitude"]),
                "start_date": start_date,
                "end_date": end_date,
                "hourly": "temperature_2m,precipitation",
                "timezone": TIMEZONE,
            },
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        hourly = payload.get("hourly")
        if not hourly or "time" not in hourly:
            raise ValueError(f"Open-Meteo returned no hourly weather for camera {camera_id}.")
        frame = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(hourly["time"]),
                "temperature_c": hourly.get("temperature_2m"),
                "precipitation_mm": hourly.get("precipitation"),
            }
        )
        air_response = session.get(
            AIR_QUALITY_URL,
            params={
                "latitude": float(camera["latitude"]),
                "longitude": float(camera["longitude"]),
                "start_date": start_date,
                "end_date": end_date,
                "hourly": "pm2_5,pm10",
                "timezone": TIMEZONE,
            },
            timeout=60,
        )
        air_response.raise_for_status()
        air_hourly = air_response.json().get("hourly")
        if not air_hourly or "time" not in air_hourly:
            raise ValueError(f"Open-Meteo returned no hourly air quality for camera {camera_id}.")
        air = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(air_hourly["time"]),
                "pm2_5_ug_m3": air_hourly.get("pm2_5"),
                "pm10_ug_m3": air_hourly.get("pm10"),
            }
        )
        frame = frame.merge(air, on="timestamp", how="left", validate="one_to_one")
        frame["camera_id"] = camera_id
        outputs.append(frame)
        time.sleep(0.1)

    if missing_cameras:
        print(f"WARNING: no coordinates for {len(missing_cameras)} camera(s): {missing_cameras}")
    if not outputs:
        raise ValueError("No camera coordinates matched detections; weather data was not written.")
    return pd.concat(outputs, ignore_index=True)[
        [
            "camera_id",
            "timestamp",
            "temperature_c",
            "precipitation_mm",
            "pm2_5_ug_m3",
            "pm10_ug_m3",
        ]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, default=DETECTIONS_YOLO11M)
    parser.add_argument("--cameras", type=Path, default=CAMERA_METADATA)
    parser.add_argument("--output", type=Path, default=WEATHER)
    args = parser.parse_args()
    for path in (args.detections, args.cameras):
        if not path.is_file():
            sys.exit(f"Required input not found: {path}")
    weather = fetch_weather(pd.read_csv(args.detections), pd.read_csv(args.cameras))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(args.output, index=False)
    print(f"wrote {len(weather)} hourly records to {args.output}")


if __name__ == "__main__":
    main()
