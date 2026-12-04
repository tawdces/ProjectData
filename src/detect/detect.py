"""Stage 3 - count COCO vehicle classes with a pretrained Ultralytics YOLO model."""
import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.config import CLEAN_IMAGES_INDEX, DETECTIONS, RAW_IMAGES

VEHICLE_CLASSES = {"car": 2, "motorcycle": 3, "bus": 5, "truck": 7}


def _level(total: int) -> str:
    if total <= 10:
        return "low"
    if total <= 25:
        return "moderate"
    return "high"


def detect(index: pd.DataFrame, model, image_root: Path, confidence: float = 0.25):
    required = {"camera_id", "timestamp", "path"}
    missing = required - set(index.columns)
    if missing:
        raise ValueError(f"Clean image index is missing columns: {', '.join(sorted(missing))}")

    image_root = image_root.resolve()
    rows = []
    items = index.to_dict("records")
    batch_size = 32
    for start in tqdm(range(0, len(items), batch_size), desc="Detecting vehicles"):
        batch = items[start : start + batch_size]
        paths = []
        for row in batch:
            image_path = (image_root / str(row["path"])).resolve()
            if image_root not in image_path.parents or not image_path.is_file():
                raise FileNotFoundError(f"Image path is missing or outside raw image folder: {row['path']}")
            paths.append(str(image_path))

        results = model.predict(
            source=paths,
            classes=list(VEHICLE_CLASSES.values()),
            conf=confidence,
            stream=True,
            verbose=False,
        )
        result_count = 0
        for row, result in zip(batch, results):
            result_count += 1
            counts = {name: 0 for name in VEHICLE_CLASSES}
            for class_id in result.boxes.cls.tolist():
                for name, coco_id in VEHICLE_CLASSES.items():
                    if int(class_id) == coco_id:
                        counts[name] += 1
                        break
            total = sum(counts.values())
            rows.append(
                {
                    "camera_id": row["camera_id"],
                    "timestamp": row["timestamp"],
                    **counts,
                    "vehicle_count": total,
                    "congestion_level": _level(total),
                    "path": row["path"],
                }
            )
        if result_count != len(batch):
            raise RuntimeError(
                f"YOLO returned {result_count} results for a batch of {len(batch)} images."
            )
    return pd.DataFrame(
        rows,
        columns=[
            "camera_id",
            "timestamp",
            *VEHICLE_CLASSES,
            "vehicle_count",
            "congestion_level",
            "path",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=CLEAN_IMAGES_INDEX)
    parser.add_argument("--output", type=Path, default=DETECTIONS)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if not args.input.is_file():
        sys.exit(f"Clean image index not found: {args.input}. Run `make clean` first.")
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be greater than 0 and at most 1")
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Ultralytics is required for detection. Install dependencies with `pip install -r requirements.txt`.")

    model = YOLO(args.model)
    detections = detect(pd.read_csv(args.input), model, RAW_IMAGES, args.confidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    detections.to_csv(args.output, index=False)
    print(f"detected {len(detections)} images -> {args.output}")


if __name__ == "__main__":
    main()
