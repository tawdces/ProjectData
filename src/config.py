"""Shared paths and constants. Every stage imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_IMAGES = ROOT / "data" / "raw" / "images"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
EXTERNAL = ROOT / "data" / "external"

IMAGES_INDEX = INTERIM / "images_index.csv"
CLEAN_IMAGES_INDEX = INTERIM / "clean_images_index.csv"
DETECTIONS = INTERIM / "detections.csv"
DETECTIONS_YOLO11M = INTERIM / "detections_yolo11m.csv"
CAMERA_METADATA = EXTERNAL / "cctv_info.csv"
CAMERA_METADATA_PUBLIC = EXTERNAL / "cctv_info_public.csv"
WEATHER = EXTERNAL / "weather.csv"
HOLIDAYS = EXTERNAL / "holidays.csv"
TRAFFY_TICKETS = EXTERNAL / "traffy_tickets.csv"
TRAFFY_FEATURES = EXTERNAL / "traffy_camera_features.csv"
ANALYTICS = PROCESSED / "traffic_analytics.csv"
DEV_ANALYTICS = PROCESSED / "dev_traffic_analytics.csv"
SHARDS = INTERIM / "shards"

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
TIMEZONE = "Asia/Bangkok"
