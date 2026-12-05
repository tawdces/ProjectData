"""Validate and combine completed clean/detection CSVs from every camera shard."""
import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config import CLEAN_IMAGES_INDEX, DETECTIONS, INTERIM, SHARDS


def _read_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return pd.read_csv(path)


def _unique_paths(frame: pd.DataFrame, label: str) -> set[str]:
    if "path" not in frame.columns:
        raise ValueError(f"{label} is missing the path column.")
    if frame["path"].isna().any():
        raise ValueError(f"{label} contains empty paths.")
    if frame["path"].duplicated().any():
        duplicates = int(frame["path"].duplicated().sum())
        raise ValueError(f"{label} contains {duplicates} duplicate path(s).")
    return set(frame["path"].astype(str))


def merge_shards(shards_dir: Path, output_dir: Path, detections_name: str = DETECTIONS.name):
    """Combine shard outputs. With a non-default detections_name, only that detections file is written."""
    manifest_path = shards_dir / "manifest.csv"
    manifest = pd.read_csv(manifest_path, dtype={"shard_id": str, "camera_id": str})
    required_manifest = {"shard_id", "camera_id", "image_count"}
    missing = required_manifest - set(manifest.columns)
    if missing:
        raise ValueError(f"Shard manifest is missing columns: {', '.join(sorted(missing))}")
    if manifest.empty:
        raise ValueError("Shard manifest is empty.")
    if manifest.duplicated(["shard_id", "camera_id"]).any():
        raise ValueError("Shard manifest contains duplicate camera assignments.")

    expected_ids = set()
    all_index_paths = set()
    clean_frames = []
    rejected_frames = []
    detection_frames = []

    shard_ids = sorted(manifest["shard_id"].astype(str).unique())
    for shard_id in shard_ids:
        shard_dir = shards_dir / f"shard_{int(shard_id):02d}"
        assignments = manifest[manifest["shard_id"].astype(str) == shard_id]
        index = _read_csv(shard_dir / "images_index.csv", f"shard {shard_id} image index")
        clean = _read_csv(shard_dir / "clean_images_index.csv", f"shard {shard_id} clean output")
        rejected = _read_csv(shard_dir / "rejected_images.csv", f"shard {shard_id} rejected output")
        detections = _read_csv(shard_dir / detections_name, f"shard {shard_id} {detections_name}")

        assigned_cameras = set(assignments["camera_id"].astype(str))
        if set(index["camera_id"].astype(str)) != assigned_cameras:
            raise ValueError(f"Shard {shard_id} image index camera IDs do not match its manifest.")
        expected_counts = assignments.assign(
            camera_id=assignments["camera_id"].astype(str)
        ).set_index("camera_id")["image_count"].astype(int)
        actual_counts = index.groupby(index["camera_id"].astype(str)).size()
        if expected_counts.to_dict() != actual_counts.to_dict():
            raise ValueError(f"Shard {shard_id} image counts do not match its manifest.")

        index_paths = _unique_paths(index, f"shard {shard_id} image index")
        if all_index_paths.intersection(index_paths):
            raise ValueError(f"Shard {shard_id} overlaps paths assigned to another shard.")
        all_index_paths.update(index_paths)

        clean_paths = _unique_paths(clean, f"shard {shard_id} clean output")
        rejected_paths = _unique_paths(rejected, f"shard {shard_id} rejected output")
        if clean_paths.intersection(rejected_paths):
            raise ValueError(f"Shard {shard_id} has paths both cleaned and rejected.")
        if clean_paths.union(rejected_paths) != index_paths:
            raise ValueError(
                f"Shard {shard_id} clean/rejected outputs do not cover every assigned input image."
            )

        detection_paths = _unique_paths(detections, f"shard {shard_id} detections")
        if detection_paths != clean_paths:
            raise ValueError(
                f"Shard {shard_id} detection paths do not match its cleaned image paths."
            )
        expected_ids.update(clean_paths)
        clean_frames.append(clean)
        rejected_frames.append(rejected)
        detection_frames.append(detections)

    combined_clean = pd.concat(clean_frames, ignore_index=True)
    combined_rejected = pd.concat(rejected_frames, ignore_index=True)
    combined_detections = pd.concat(detection_frames, ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    clean_output = output_dir / CLEAN_IMAGES_INDEX.name
    rejected_output = output_dir / "rejected_images.csv"
    detections_output = output_dir / detections_name
    combined_detections.to_csv(detections_output, index=False)
    if detections_name != DETECTIONS.name:
        print(f"merged {len(shard_ids)} shards: {len(combined_detections)} detections -> {detections_output}")
        return {"clean": combined_clean, "rejected": combined_rejected, "detections": combined_detections}
    combined_clean.to_csv(clean_output, index=False)
    combined_rejected.to_csv(rejected_output, index=False)
    print(
        f"merged {len(shard_ids)} shards: {len(all_index_paths)} inputs, "
        f"{len(combined_clean)} cleaned, {len(combined_rejected)} rejected, "
        f"{len(combined_detections)} detections"
    )
    print(f"wrote {clean_output}, {rejected_output}, and {detections_output}")
    return {
        "clean": combined_clean,
        "rejected": combined_rejected,
        "detections": combined_detections,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-dir", type=Path, default=SHARDS)
    parser.add_argument("--output-dir", type=Path, default=INTERIM)
    parser.add_argument("--detections-name", default=DETECTIONS.name,
                        help="shard detections file to combine, e.g. detections_yolo11m.csv")
    args = parser.parse_args()
    try:
        merge_shards(args.shards_dir, args.output_dir, detections_name=args.detections_name)
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
