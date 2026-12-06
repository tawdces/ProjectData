"""Stage 2 - validate images and remove blank (black/white) or repeated frames."""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageStat
from tqdm import tqdm

from src.config import CLEAN_IMAGES_INDEX, IMAGE_EXTS, IMAGES_INDEX, RAW_IMAGES


def limit_index(index: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Select a deterministic, camera-balanced sample across each camera's timeline."""
    if limit < 0:
        raise ValueError("Image limit must be zero or greater.")
    if limit == 0 or len(index) <= limit:
        return index
    if "camera_id" not in index:
        return index.head(limit)

    groups = [
        group.sort_values("timestamp", kind="stable")
        for _, group in index.groupby("camera_id", sort=True)
    ]
    base, remainder = divmod(limit, len(groups))
    allocations = [
        min(len(group), base + (position < remainder))
        for position, group in enumerate(groups)
    ]
    remaining = limit - sum(allocations)
    while remaining:
        candidates = [
            position
            for position, group in enumerate(groups)
            if allocations[position] < len(group)
        ]
        if not candidates:
            break
        position = max(
            candidates,
            key=lambda item: (len(groups[item]) - allocations[item], -item),
        )
        allocations[position] += 1
        remaining -= 1

    selected = []
    for group, count in zip(groups, allocations):
        if not count:
            continue
        if count == 1:
            positions = [len(group) // 2]
        else:
            positions = [
                round(position * (len(group) - 1) / (count - 1))
                for position in range(count)
            ]
        selected.append(group.iloc[positions])
    return pd.concat(selected).sort_values(["camera_id", "timestamp"], kind="stable")


def _image_status(path: Path):
    """Return a rejection reason, or None for a readable image with content.

    Blank frames are rejected: all black, or all white (the feeds return
    all-white frames around 07:00-08:59, on which YOLO counts nothing).
    """
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            gray = image.convert("L")
            stats = ImageStat.Stat(gray)
            if stats.stddev[0] <= 2.5:
                if stats.mean[0] <= 2.5:
                    return "black"
                if stats.mean[0] >= 252.5:
                    return "white"
    except (OSError, ValueError, Image.DecompressionBombError):
        return "unreadable"
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_index(index: pd.DataFrame, raw_root: Path):
    required = {"camera_id", "timestamp", "path"}
    missing = required - set(index.columns)
    if missing:
        raise ValueError(f"Image index is missing columns: {', '.join(sorted(missing))}")

    kept = []
    rejected = []
    seen = set()
    root = raw_root.resolve()

    for row in tqdm(index.to_dict("records"), total=len(index), desc="Cleaning images", unit="image"):
        rel_path = Path(str(row["path"]))
        path = (root / rel_path).resolve()
        if root not in path.parents or path.suffix.lower() not in IMAGE_EXTS:
            rejected.append({**row, "reason": "invalid_path"})
            continue
        if not path.is_file():
            rejected.append({**row, "reason": "missing"})
            continue

        reason = _image_status(path)
        if reason is None:
            key = (str(row["camera_id"]), _sha256(path))
            if key in seen:
                reason = "duplicate_frame"
            else:
                seen.add(key)

        if reason:
            rejected.append({**row, "reason": reason})
        else:
            kept.append(row)

    return pd.DataFrame(kept, columns=index.columns), pd.DataFrame(
        rejected, columns=[*index.columns, "reason"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=IMAGES_INDEX)
    parser.add_argument("--output", type=Path, default=CLEAN_IMAGES_INDEX)
    parser.add_argument("--rejected", type=Path, default=CLEAN_IMAGES_INDEX.with_name("rejected_images.csv"))
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="maximum images to clean; samples evenly across cameras and timestamps (0 = no limit)",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or greater")
    if not args.input.is_file():
        sys.exit(f"Image index not found: {args.input}. Run `make ingest` first.")

    index = limit_index(pd.read_csv(args.input), args.limit)
    print(f"selected {len(index)} image(s) for cleaning")
    cleaned, rejected = clean_index(index, RAW_IMAGES)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.rejected.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False)
    rejected.to_csv(args.rejected, index=False)
    print(f"kept: {len(cleaned)} | rejected: {len(rejected)}")
    print(f"wrote {args.output} and {args.rejected}")


if __name__ == "__main__":
    main()
