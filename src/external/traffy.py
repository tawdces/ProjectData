"""Fetch Traffy Fondue citizen complaints and count them around each CCTV camera.

Traffy Fondue (https://traffy.in.th) is the BMA's public complaint platform. Its
public API returns tickets with coordinates and a free-text description. The
problem-type fields are empty for recent tickets, so tickets are categorized
by Thai keywords in the description. Only the category is stored: free text,
addresses, and photos can contain personal details and are dropped.
"""
import argparse
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.config import (
    CAMERA_METADATA,
    CAMERA_METADATA_PUBLIC,
    DETECTIONS_YOLO11M,
    TIMEZONE,
    TRAFFY_FEATURES,
    TRAFFY_TICKETS,
)

TRAFFY_URL = "https://publicapi.traffy.in.th/share/teamchadchart/search"
DEFAULT_RADIUS_M = 500
EARTH_RADIUS_M = 6_371_000

# Checked in order; the first match wins. Traffic comes before streetlight so
# that "ไฟจราจร" (traffic light) is not read as a street lamp.
CATEGORY_PATTERNS = [
    ("traffic", r"รถติด|การจราจร|จราจรติด|ติดขัด|ไฟจราจร|สัญญาณไฟ|ไฟแดง"),
    ("flooding", r"น้ำท่วม|ท่วมขัง|น้ำขัง|ระบายน้ำ|ท่อตัน|ท่อระบาย"),
    ("obstruction", r"จอด|กีดขวาง|ขวางทาง|ตั้งวาง|วางของ"),
    ("sidewalk", r"ทางเท้า|ฟุตบาท|ฟุตปาธ"),
    ("streetlight", r"ไฟถนน|ไฟส่องสว่าง|ไฟฟ้าส่องสว่าง|เสาไฟ|ไฟดับ|ไฟไม่ติด"),
    ("road_surface", r"หลุม|ผิวถนน|ผิวจราจร|ถนนชำรุด|ถนนพัง|ถนนทรุด|ถนนแตก|ฝาท่อ"),
]
CATEGORIES = [name for name, _ in CATEGORY_PATTERNS] + ["other"]
_COMPILED = [(name, re.compile(pattern)) for name, pattern in CATEGORY_PATTERNS]
TICKET_COLUMNS = ["ticket_id", "timestamp", "latitude", "longitude", "state", "category"]


def classify(description) -> str:
    if not isinstance(description, str):
        return "other"
    for name, pattern in _COMPILED:
        if pattern.search(description):
            return name
    return "other"


def fetch_tickets(
    start: str,
    end: str,
    session=requests,
    page_size: int = 1000,
    pause: float = 0.2,
    max_pages: int = 500,
) -> pd.DataFrame:
    """Return tickets whose Bangkok-local date falls within [start, end]."""
    start_day, end_day = date.fromisoformat(start), date.fromisoformat(end)
    if end_day < start_day:
        raise ValueError("end must not be before start")
    # The API filters on UTC timestamps; pad by a day and filter locally.
    params = {
        "start": (start_day - timedelta(days=1)).isoformat(),
        "end": (end_day + timedelta(days=1)).isoformat(),
        "limit": page_size,
    }
    raw = []
    for page in range(max_pages):
        response = session.get(TRAFFY_URL, params={**params, "offset": page * page_size}, timeout=60)
        response.raise_for_status()
        payload = response.json()
        results = payload.get("results") or []
        raw.extend(results)
        total = payload.get("total")
        if not results or (total is not None and (page + 1) * page_size >= total):
            break
        if pause:
            time.sleep(pause)
    else:
        raise RuntimeError(f"Traffy pagination did not finish within {max_pages} pages.")

    rows = []
    for ticket in raw:
        coords = ticket.get("coords") or []
        if len(coords) != 2:
            continue
        try:
            longitude, latitude = float(coords[0]), float(coords[1])
        except (TypeError, ValueError):
            continue
        rows.append(
            {
                "ticket_id": ticket.get("ticket_id"),
                "timestamp": ticket.get("timestamp"),
                "latitude": latitude,
                "longitude": longitude,
                "state": ticket.get("state"),
                "category": classify(ticket.get("description")),
            }
        )
    tickets = pd.DataFrame(rows, columns=TICKET_COLUMNS)
    if tickets.empty:
        return tickets
    stamps = pd.to_datetime(tickets["timestamp"], utc=True, format="ISO8601", errors="coerce")
    tickets["timestamp"] = stamps.dt.tz_convert(TIMEZONE).dt.tz_localize(None)
    tickets = tickets.dropna(subset=["ticket_id", "timestamp"])
    local_day = tickets["timestamp"].dt.date
    tickets = tickets[(local_day >= start_day) & (local_day <= end_day)]
    return (
        tickets.drop_duplicates("ticket_id")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def camera_complaint_features(
    tickets: pd.DataFrame, cameras: pd.DataFrame, radius_m: int = DEFAULT_RADIUS_M
) -> pd.DataFrame:
    """Count tickets, overall and per category, within radius_m of each camera."""
    for name, frame, needed in (
        ("Tickets", tickets, {"latitude", "longitude", "category"}),
        ("Camera metadata", cameras, {"camera_id", "latitude", "longitude"}),
    ):
        missing = needed - set(frame.columns)
        if missing:
            raise ValueError(f"{name} are missing columns: {', '.join(sorted(missing))}")

    cams = cameras.dropna(subset=["latitude", "longitude"]).drop_duplicates("camera_id")
    suffix = f"_{radius_m}m"
    columns = [f"traffy_total{suffix}"] + [f"traffy_{c}{suffix}" for c in CATEGORIES]
    if cams.empty:
        return pd.DataFrame(columns=["camera_id", *columns])

    if tickets.empty:
        within = np.zeros((len(cams), 0), dtype=bool)
        categories = np.array([], dtype=object)
    else:
        lat1 = np.radians(cams["latitude"].to_numpy(float))[:, None]
        lon1 = np.radians(cams["longitude"].to_numpy(float))[:, None]
        lat2 = np.radians(tickets["latitude"].to_numpy(float))[None, :]
        lon2 = np.radians(tickets["longitude"].to_numpy(float))[None, :]
        a = (
            np.sin((lat2 - lat1) / 2) ** 2
            + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        )
        distance = 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))
        within = distance <= radius_m
        categories = tickets["category"].to_numpy()

    features = pd.DataFrame({"camera_id": cams["camera_id"].to_numpy()})
    features[f"traffy_total{suffix}"] = within.sum(axis=1)
    for category in CATEGORIES:
        features[f"traffy_{category}{suffix}"] = (within & (categories == category)).sum(axis=1)
    return features


def _date_range(detections_path: Path):
    times = pd.to_datetime(pd.read_csv(detections_path, usecols=["timestamp"])["timestamp"], errors="coerce")
    times = times.dropna()
    if times.empty:
        raise ValueError(f"No valid timestamps in {detections_path}")
    return times.min().date().isoformat(), times.max().date().isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--detections", type=Path, default=DETECTIONS_YOLO11M,
                        help="used for the date range when --start/--end are not given")
    parser.add_argument("--start", help="first Bangkok-local date, YYYY-MM-DD")
    parser.add_argument("--end", help="last Bangkok-local date, YYYY-MM-DD")
    parser.add_argument("--cameras", type=Path, default=None,
                        help=f"camera CSV with coordinates (default: {CAMERA_METADATA.name}, "
                             f"else {CAMERA_METADATA_PUBLIC.name})")
    parser.add_argument("--radius", type=int, default=DEFAULT_RADIUS_M, help="radius in metres")
    parser.add_argument("--tickets-output", type=Path, default=TRAFFY_TICKETS)
    parser.add_argument("--features-output", type=Path, default=TRAFFY_FEATURES)
    parser.add_argument("--cached", action="store_true",
                        help="reuse --tickets-output if it exists instead of calling the API")
    args = parser.parse_args()

    cameras_path = args.cameras or (CAMERA_METADATA if CAMERA_METADATA.is_file() else CAMERA_METADATA_PUBLIC)
    if not cameras_path.is_file():
        sys.exit(f"Camera metadata not found: {cameras_path}")
    if args.radius <= 0:
        parser.error("--radius must be positive")

    if args.cached and args.tickets_output.is_file():
        tickets = pd.read_csv(args.tickets_output, parse_dates=["timestamp"])
        print(f"reused {len(tickets)} tickets from {args.tickets_output}")
    else:
        if args.start and args.end:
            start, end = args.start, args.end
        elif args.detections.is_file():
            start, end = _date_range(args.detections)
        else:
            sys.exit(f"Give --start and --end, or provide detections at {args.detections}")
        tickets = fetch_tickets(start, end)
        args.tickets_output.parent.mkdir(parents=True, exist_ok=True)
        tickets.to_csv(args.tickets_output, index=False)
        print(f"wrote {len(tickets)} tickets ({start} to {end}) to {args.tickets_output}")

    features = camera_complaint_features(tickets, pd.read_csv(cameras_path), radius_m=args.radius)
    args.features_output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.features_output, index=False)
    print(f"wrote complaint counts within {args.radius} m for {len(features)} cameras to {args.features_output}")
    print(tickets["category"].value_counts().to_string())


if __name__ == "__main__":
    main()
