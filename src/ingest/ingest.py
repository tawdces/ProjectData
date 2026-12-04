"""Stage 1 - Ingest: scan raw images -> images_index.csv.

Usage:
    python -m src.ingest.ingest            # build the index
    python -m src.ingest.ingest --check    # show sample names + parse rate only
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ExifTags

from src.config import IMAGE_EXTS, IMAGES_INDEX, RAW_IMAGES

# Matches 20260825_061000, 2026-08-25_06-10-00, 20260825T061000, etc.
TS_RE = re.compile(
    r"(?<!\d)(\d{4})[-_]?(\d{2})[-_]?(\d{2})[-_T ]?"
    r"(\d{2})[-_:]?(\d{2})[-_:]?(\d{2})(?!\d)"
)
EXIF_TAGS = {name: tag for tag, name in ExifTags.TAGS.items()}


def _exif_timestamp(path: Path):
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            value = exif.get(EXIF_TAGS.get("DateTimeOriginal"))
            if value:
                return pd.to_datetime(value, format="%Y:%m:%d %H:%M:%S", errors="coerce")
    except (OSError, ValueError):
        return None
    return None


def parse(path: Path):
    stem = path.stem
    m = TS_RE.search(stem)
    ts = None
    if m:
        try:
            ts = pd.Timestamp(*map(int, m.groups()))
        except ValueError:
            ts = None
    if ts is None:
        ts = _exif_timestamp(path)

    # camera_id: sub-folder name if images are grouped by camera, else filename part outside the timestamp
    try:
        parent_relative = path.parent.resolve().relative_to(RAW_IMAGES.resolve())
        is_top_level = not parent_relative.parts
    except ValueError:
        is_top_level = path.parent == Path(".")
    if not is_top_level:
        cam = path.parent.name
    elif m:
        cam = (stem[: m.start()] + stem[m.end():]).strip("-_ ")
    else:
        cam = stem
    return cam or None, ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    files = sorted(p for p in RAW_IMAGES.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        sys.exit(f"No images found under {RAW_IMAGES}")

    rows = []
    for p in files:
        cam, ts = parse(p)
        rows.append({"camera_id": cam, "timestamp": ts, "path": str(p.relative_to(RAW_IMAGES))})
    df = pd.DataFrame(rows)

    ok = df["camera_id"].notna() & df["timestamp"].notna()
    print(f"images: {len(df)} | parsed: {ok.sum()} ({ok.mean():.1%}) | cameras: {df['camera_id'].nunique()}")
    print("sample paths:", *(ascii(path) for path in df["path"].head(5)), sep="\n  ")
    if ok.any():
        print(f"time range: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    if args.check:
        return
    if (~ok).any():
        print(f"WARNING: {(~ok).sum()} files failed to parse; fix TS_RE/parse() in src/ingest/ingest.py")

    IMAGES_INDEX.parent.mkdir(parents=True, exist_ok=True)
    df[ok].sort_values(["camera_id", "timestamp"]).to_csv(IMAGES_INDEX, index=False)
    print(f"wrote {IMAGES_INDEX}")


if __name__ == "__main__":
    main()
