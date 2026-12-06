"""Image-brightness check: are evening drops in detections a darkness artefact?

YOLO may miss vehicles in dark images, which would make evening detections
fall even when traffic does not. This stage samples one image per
camera/date/hour, records its mean luminance (0-255 grayscale), and
``brightness_check`` relates luminance to detections:

* across cameras - do cameras with darker evening images show larger
  evening drops in detections?
* within camera and hour - on dates when the same camera at the same hour
  is brighter, are there more detections?

Needs the raw images, which stay local; the sample CSV can be shared.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ANALYTICS, IMAGE_LUMINANCE, RAW_IMAGES

LAST_FULL_HOUR = 20
EVENING_HOURS = (19, 20)
AFTERNOON_HOURS = (15, 16, 17)
DAYTIME_HOURS = range(10, 17)

CHECK_COLUMNS = ["check", "spearman_r", "p_value", "n", "description"]


def image_luminance(path: Path) -> float:
    from PIL import Image, ImageStat

    try:
        with Image.open(path) as image:
            image.draft("L", (160, 90))  # decode at reduced size; enough for a mean
            return float(ImageStat.Stat(image.convert("L")).mean[0])
    except (OSError, ValueError):
        return np.nan


def sample_luminance(analytics: pd.DataFrame, raw_root: Path, seed: int = 0, workers: int = 8) -> pd.DataFrame:
    """Mean luminance of one randomly chosen image per camera/date/hour."""
    frame = analytics.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"])
    frame["date"] = frame["timestamp"].dt.strftime("%Y-%m-%d")
    frame["hour"] = frame["timestamp"].dt.hour
    frame = frame.loc[frame["hour"] <= LAST_FULL_HOUR]
    sample = frame.groupby(["camera_id", "date", "hour"]).sample(1, random_state=seed)
    root = raw_root.resolve()
    paths = [root / Path(str(p).replace("\\", "/")) for p in sample["path"]]
    with ThreadPoolExecutor(workers) as pool:
        sample["luminance"] = list(pool.map(image_luminance, paths))
    return sample[["camera_id", "timestamp", "date", "hour", "vehicle_count", "luminance"]].reset_index(drop=True)


def camera_brightness(samples: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Per camera: daytime and evening luminance, and evening/afternoon detection ratio."""
    lum = samples.dropna(subset=["luminance"])
    day = lum.loc[lum["hour"].isin(DAYTIME_HOURS)].groupby("camera_id")["luminance"].mean()
    evening = lum.loc[lum["hour"].isin(EVENING_HOURS)].groupby("camera_id")["luminance"].mean()
    hourly = frame.groupby(["camera_id", "hour"])["vehicle_count"].mean().unstack("hour")
    late = hourly[[h for h in EVENING_HOURS if h in hourly]].mean(axis=1)
    afternoon = hourly[[h for h in AFTERNOON_HOURS if h in hourly]].mean(axis=1)
    table = pd.DataFrame(
        {
            "day_luminance": day,
            "evening_luminance": evening,
            "evening_to_afternoon_ratio": late / afternoon.replace(0, np.nan),
        }
    )
    table["luminance_drop"] = table["evening_luminance"] / table["day_luminance"]
    table.index.name = "camera_id"
    return table.reset_index()


def brightness_check(samples: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import spearmanr

    rows = []
    cameras = camera_brightness(samples, frame).dropna()
    for column, description in (
        ("evening_luminance", "Across cameras: evening (19-20h) luminance vs. evening/afternoon detection ratio"),
        ("luminance_drop", "Across cameras: evening/daytime luminance vs. evening/afternoon detection ratio"),
    ):
        rows.append(_spearman(spearmanr, cameras[column], cameras["evening_to_afternoon_ratio"], column, description))

    lum = samples.dropna(subset=["luminance"]).copy()
    group = lum.groupby(["camera_id", "hour"])
    lum["luminance_dev"] = lum["luminance"] - group["luminance"].transform("mean")
    lum["count_dev"] = lum["vehicle_count"] - group["vehicle_count"].transform("mean")
    for name, hours, description in (
        ("within_camera_evening", (18, 19, 20), "Same camera and hour, across dates, 18-20h: luminance vs. detections"),
        ("within_camera_daytime", tuple(DAYTIME_HOURS), "Same camera and hour, across dates, 10-16h: luminance vs. detections"),
    ):
        subset = lum.loc[lum["hour"].isin(hours)]
        rows.append(_spearman(spearmanr, subset["luminance_dev"], subset["count_dev"], name, description))
    return pd.DataFrame(rows, columns=CHECK_COLUMNS)


def _spearman(spearmanr, x, y, name, description):
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return {"check": name, "spearman_r": np.nan, "p_value": np.nan, "n": len(x), "description": description}
    result = spearmanr(x, y)
    return {
        "check": name,
        "spearman_r": float(result.statistic),
        "p_value": float(result.pvalue),
        "n": int(len(x)),
        "description": description,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=ANALYTICS)
    parser.add_argument("--raw-root", type=Path, default=RAW_IMAGES)
    parser.add_argument("--output", type=Path, default=IMAGE_LUMINANCE)
    args = parser.parse_args()
    if not args.input.is_file():
        sys.exit(f"Analytics table not found: {args.input}. Run `make merge` first.")
    samples = sample_luminance(pd.read_csv(args.input), args.raw_root)
    missing = int(samples["luminance"].isna().sum())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    samples.to_csv(args.output, index=False)
    print(f"wrote {len(samples):,} luminance samples ({missing} unreadable) -> {args.output}")


if __name__ == "__main__":
    main()
