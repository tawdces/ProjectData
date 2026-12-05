import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.partition.merge_shards import merge_shards
from src.partition.run_shard import run_shard
from src.partition.split import split_index


class ModelShardTests(unittest.TestCase):
    def test_worker_writes_named_detections_without_touching_default(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            shard_dir = Path(temp_dir) / "shard_01"
            shard_dir.mkdir()
            row = pd.DataFrame([{"camera_id": "A", "timestamp": "2026-01-01", "path": "a.jpg"}])
            row.to_csv(shard_dir / "images_index.csv", index=False)
            row.to_csv(shard_dir / "clean_images_index.csv", index=False)
            fake = pd.DataFrame([{"camera_id": "A", "timestamp": "2026-01-01", "path": "a.jpg", "vehicle_count": 4}])
            with patch("ultralytics.YOLO") as yolo, patch("src.partition.run_shard.detect", return_value=fake):
                run_shard(shard_dir, stage="detect", model_name="yolo11m.pt", detections_name="detections_yolo11m.csv")
            yolo.assert_called_once_with("yolo11m.pt")
            self.assertTrue((shard_dir / "detections_yolo11m.csv").is_file())
            self.assertFalse((shard_dir / "detections.csv").exists())

    def test_merge_named_detections_writes_only_that_file(self):
        index = pd.DataFrame(
            [{"camera_id": str(c), "timestamp": "2026-01-01 08:00", "path": f"{c}/1.jpg"} for c in range(3)]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            split_index(index, root / "shards", cameras_per_shard=2)
            for shard_dir in sorted((root / "shards").glob("shard_*")):
                shard_index = pd.read_csv(shard_dir / "images_index.csv")
                shard_index.to_csv(shard_dir / "clean_images_index.csv", index=False)
                pd.DataFrame(columns=[*shard_index.columns, "reason"]).to_csv(shard_dir / "rejected_images.csv", index=False)
                shard_index.assign(vehicle_count=2).to_csv(shard_dir / "detections_yolo11m.csv", index=False)
            merge_shards(root / "shards", root / "out", detections_name="detections_yolo11m.csv")
            written = sorted(p.name for p in (root / "out").iterdir())
        self.assertEqual(written, ["detections_yolo11m.csv"])


if __name__ == "__main__":
    unittest.main()
