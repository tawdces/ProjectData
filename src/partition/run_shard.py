"""Clean and/or run YOLO on one independent camera shard."""
import argparse
import sys
from pathlib import Path

import pandas as pd

from src.clean.clean import clean_index
from src.config import RAW_IMAGES, SHARDS
from src.detect.detect import detect


def run_shard(
    shard_dir: Path,
    stage: str = "all",
    model_name: str = "yolov8n.pt",
    confidence: float = 0.25,
    batch_size: int = 32,
    device: str | None = None,
    detections_name: str = "detections.csv",
):
    index_path = shard_dir / "images_index.csv"
    clean_path = shard_dir / "clean_images_index.csv"
    rejected_path = shard_dir / "rejected_images.csv"
    detections_path = shard_dir / detections_name
    if not index_path.is_file():
        raise FileNotFoundError(f"Shard index not found: {index_path}. Run `make split-shards` first.")

    if stage in ("clean", "all"):
        index = pd.read_csv(index_path)
        cleaned, rejected = clean_index(index, RAW_IMAGES)
        shard_dir.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(clean_path, index=False)
        rejected.to_csv(rejected_path, index=False)
        print(f"cleaned {len(cleaned)}; rejected {len(rejected)} -> {clean_path}")

    if stage in ("detect", "all"):
        if not clean_path.is_file():
            raise FileNotFoundError(
                f"Cleaned shard not found: {clean_path}. Run this shard with --stage clean first."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is required for detection. Install dependencies with "
                "`pip install -r requirements.txt`."
            ) from exc
        model = YOLO(model_name)
        detections = detect(
            pd.read_csv(clean_path),
            model,
            RAW_IMAGES,
            confidence=confidence,
            batch_size=batch_size,
            device=device,
        )
        detections.to_csv(detections_path, index=False)
        print(f"detected {len(detections)} images -> {detections_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, required=True, help="1-based shard number")
    parser.add_argument("--shards-dir", type=Path, default=SHARDS)
    parser.add_argument("--stage", choices=("clean", "detect", "all"), default="all")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None, help="YOLO device, e.g. '0', 'cuda:0', or 'cpu'")
    parser.add_argument("--detections-name", default="detections.csv",
                        help="detections file name inside the shard folder, e.g. detections_yolo11m.csv")
    args = parser.parse_args()
    if args.shard < 1:
        parser.error("--shard must be at least 1")
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be greater than 0 and at most 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    shard_dir = args.shards_dir / f"shard_{args.shard:02d}"
    try:
        run_shard(
            shard_dir,
            stage=args.stage,
            model_name=args.model,
            confidence=args.confidence,
            batch_size=args.batch_size,
            device=args.device,
            detections_name=args.detections_name,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
