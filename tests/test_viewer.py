import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.viewer import available_rows, filter_rows, summarize_boxes


def _rows():
    return pd.DataFrame(
        [
            {"camera_id": 1, "timestamp": "2026-08-25 08:00:00", "vehicle_count": 3, "precipitation_mm": 0.0, "path": "cctv_images/1/a.jpg"},
            {"camera_id": 1, "timestamp": "2026-08-25 20:00:00", "vehicle_count": 0, "precipitation_mm": 2.0, "path": "cctv_images/1/b.jpg"},
            {"camera_id": 2, "timestamp": "2026-08-25 12:00:00", "vehicle_count": 12, "precipitation_mm": 0.6, "path": "cctv_images/2/c.jpg"},
        ]
    ).assign(timestamp=lambda d: pd.to_datetime(d["timestamp"]))


class AvailableRowsTests(unittest.TestCase):
    def test_keeps_only_rows_whose_image_exists_inside_the_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "cctv_images" / "1").mkdir(parents=True)
            (root / "cctv_images" / "1" / "a.jpg").write_bytes(b"x")
            data = pd.concat(
                [_rows(), pd.DataFrame([{"camera_id": 9, "path": "../outside.jpg"}])],
                ignore_index=True,
            )
            (root.parent / "outside.jpg").write_bytes(b"x")
            try:
                kept = available_rows(data, root)
            finally:
                (root.parent / "outside.jpg").unlink()
        self.assertEqual(kept["path"].tolist(), ["cctv_images/1/a.jpg"])


class FilterRowsTests(unittest.TestCase):
    def test_filters_by_period_rain_and_count(self):
        data = _rows()
        self.assertEqual(filter_rows(data, period="day")["path"].tolist(), ["cctv_images/1/a.jpg", "cctv_images/2/c.jpg"])
        self.assertEqual(filter_rows(data, period="night")["path"].tolist(), ["cctv_images/1/b.jpg"])
        self.assertEqual(filter_rows(data, rain_only=True)["path"].tolist(), ["cctv_images/1/b.jpg", "cctv_images/2/c.jpg"])
        self.assertEqual(filter_rows(data, count_range=(0, 0))["path"].tolist(), ["cctv_images/1/b.jpg"])
        self.assertEqual(filter_rows(data, period="all")["path"].tolist(), data["path"].tolist())


class SummarizeBoxesTests(unittest.TestCase):
    def test_names_classes_and_measures_boxes(self):
        boxes = summarize_boxes(
            class_ids=[2, 3, 2],
            confidences=[0.9, 0.4, 0.3],
            xyxy=[[0, 0, 10, 20], [5, 5, 7, 9], [1, 1, 2, 2]],
        )
        self.assertEqual(boxes["vehicle"].tolist(), ["car", "motorcycle", "car"])
        self.assertEqual(boxes["confidence"].tolist(), [0.9, 0.4, 0.3])
        self.assertEqual(boxes["width_px"].tolist(), [10, 2, 1])
        self.assertEqual(boxes["height_px"].tolist(), [20, 4, 1])

    def test_empty_detection_gives_empty_table(self):
        self.assertTrue(summarize_boxes([], [], []).empty)


if __name__ == "__main__":
    unittest.main()
