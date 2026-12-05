"""Create deterministic, camera-based image-index shards for independent workers."""
import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config import IMAGES_INDEX, SHARDS


def split_index(index: pd.DataFrame, output_dir: Path, cameras_per_shard: int = 20):
    required = {"camera_id", "timestamp", "path"}
    missing = required - set(index.columns)
    if missing:
        raise ValueError(f"Image index is missing columns: {', '.join(sorted(missing))}")
    if index["camera_id"].isna().any():
        raise ValueError("Image index contains rows without camera_id; fix ingest before splitting.")
    if cameras_per_shard < 1:
        raise ValueError("cameras_per_shard must be at least 1.")
    if index["path"].duplicated().any():
        raise ValueError("Image index contains duplicate paths; refusing to create overlapping shards.")

    camera_ids = sorted(index["camera_id"].astype(str).unique())
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    shard_count = (len(camera_ids) + cameras_per_shard - 1) // cameras_per_shard

    for shard_number in range(shard_count):
        shard_id = f"{shard_number + 1:02d}"
        cameras = camera_ids[
            shard_number * cameras_per_shard : (shard_number + 1) * cameras_per_shard
        ]
        mask = index["camera_id"].astype(str).isin(cameras)
        shard_index = index.loc[mask].sort_values(
            ["camera_id", "timestamp", "path"], kind="stable"
        )
        shard_dir = output_dir / f"shard_{shard_id}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        shard_index.to_csv(shard_dir / "images_index.csv", index=False)
        for camera_id, camera_index in shard_index.groupby("camera_id", sort=True):
            manifest_rows.append(
                {
                    "shard_id": shard_id,
                    "camera_id": camera_id,
                    "image_count": len(camera_index),
                }
            )
        print(
            f"shard {shard_id}/{shard_count}: "
            f"{len(cameras)} cameras, {len(shard_index)} images -> {shard_dir}"
        )

    manifest = pd.DataFrame(manifest_rows, columns=["shard_id", "camera_id", "image_count"])
    manifest.to_csv(output_dir / "manifest.csv", index=False)
    print(f"wrote {len(manifest)} camera assignments to {output_dir / 'manifest.csv'}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=IMAGES_INDEX)
    parser.add_argument("--output-dir", type=Path, default=SHARDS)
    parser.add_argument("--cameras-per-shard", type=int, default=20)
    args = parser.parse_args()
    if args.cameras_per_shard < 1:
        parser.error("--cameras-per-shard must be at least 1")
    if not args.input.is_file():
        sys.exit(f"Image index not found: {args.input}. Run `make ingest` first.")
    split_index(pd.read_csv(args.input), args.output_dir, args.cameras_per_shard)


if __name__ == "__main__":
    main()
