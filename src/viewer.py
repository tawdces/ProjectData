"""Helpers for the dashboard's YOLO image viewer page."""
import os
from pathlib import Path

import pandas as pd

from src.detect.detect import VEHICLE_CLASSES

COCO_NAMES = {coco_id: name for name, coco_id in VEHICLE_CLASSES.items()}
RAIN_THRESHOLD_MM = 0.5
DAY_HOURS = range(6, 18)  # 06:00-17:59; images run until about 21:00


def available_rows(data: pd.DataFrame, image_root: Path) -> pd.DataFrame:
    """Rows whose image file exists on this computer, inside image_root."""
    # One directory walk is far faster than a stat per row on 60k images, and a
    # path such as "../x.jpg" can never match a file listed under the root.
    root = Path(image_root)
    if not root.is_dir():
        return data.iloc[0:0]
    present = {
        str(Path(dirpath, name).relative_to(root).as_posix())
        for dirpath, _, names in os.walk(root)
        for name in names
    }
    normalized = data["path"].map(lambda p: p.replace("\\", "/") if isinstance(p, str) else None)
    return data[normalized.isin(present)]


def filter_rows(
    data: pd.DataFrame,
    period: str = "all",
    rain_only: bool = False,
    count_range: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Filter by time of day ('all', 'day', 'night'), rain, and CSV vehicle count."""
    mask = pd.Series(True, index=data.index)
    hours = pd.to_datetime(data["timestamp"]).dt.hour
    if period == "day":
        mask &= hours.isin(DAY_HOURS)
    elif period == "night":
        mask &= ~hours.isin(DAY_HOURS)
    elif period != "all":
        raise ValueError(f"Unknown period: {period}")
    if rain_only:
        mask &= data["precipitation_mm"].fillna(0) >= RAIN_THRESHOLD_MM
    if count_range is not None:
        low, high = count_range
        mask &= data["vehicle_count"].between(low, high)
    return data[mask]


def summarize_boxes(class_ids, confidences, xyxy) -> pd.DataFrame:
    """One row per detected box: vehicle name, confidence, and size in pixels."""
    rows = [
        {
            "vehicle": COCO_NAMES.get(int(class_id), str(int(class_id))),
            "confidence": round(float(confidence), 3),
            "width_px": int(round(box[2] - box[0])),
            "height_px": int(round(box[3] - box[1])),
        }
        for class_id, confidence, box in zip(class_ids, confidences, xyxy)
    ]
    return pd.DataFrame(rows, columns=["vehicle", "confidence", "width_px", "height_px"])
