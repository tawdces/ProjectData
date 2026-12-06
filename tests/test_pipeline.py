import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image

from src.clean.clean import clean_index, limit_index
from src.analysis.analyze import analyze
from src.detect.detect import detect, slice_shard
from src.external.weather import AIR_QUALITY_URL, ARCHIVE_URL, fetch_weather
from src.ingest.ingest import parse
from src.merge.merge import merge_data
from src.partition.merge_shards import merge_shards
from src.partition.run_shard import run_shard
from src.partition.split import split_index


class IngestTests(unittest.TestCase):
    def test_parses_camera_and_timestamp_from_filename(self):
        camera_id, timestamp = parse(Path("CAM_12_2026-08-25_06-10-00.jpg"))
        self.assertEqual(camera_id, "CAM_12")
        self.assertEqual(timestamp, pd.Timestamp("2026-08-25 06:10:00"))


class CleanTests(unittest.TestCase):
    def test_removes_black_and_same_camera_duplicate_images(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            Image.new("RGB", (4, 4), "black").save(root / "black.jpg")
            Image.new("RGB", (4, 4), "red").save(root / "red.jpg")
            Image.new("RGB", (4, 4), "red").save(root / "red-copy.jpg")
            index = pd.DataFrame(
                [
                    {"camera_id": "A", "timestamp": "2026-01-01", "path": name}
                    for name in ("black.jpg", "red.jpg", "red-copy.jpg")
                ]
            )
            clean, rejected = clean_index(index, root)
        self.assertEqual(clean["path"].tolist(), ["red.jpg"])
        self.assertCountEqual(rejected["reason"].tolist(), ["black", "duplicate_frame"])

    def test_removes_blank_white_frames(self):
        # The camera feeds return all-white frames around 07:00-08:59.
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            Image.new("RGB", (4, 4), "white").save(root / "white.jpg")
            Image.new("RGB", (4, 4), (250, 250, 250)).save(root / "light.jpg")
            index = pd.DataFrame(
                [
                    {"camera_id": "A", "timestamp": "2026-01-01", "path": "white.jpg"},
                    {"camera_id": "B", "timestamp": "2026-01-01", "path": "light.jpg"},
                ]
            )
            clean, rejected = clean_index(index, root)
        self.assertEqual(clean["path"].tolist(), ["light.jpg"])
        self.assertEqual(rejected["reason"].tolist(), ["white"])

    def test_limit_samples_across_cameras_and_timestamps(self):
        index = pd.DataFrame(
            [
                {"camera_id": camera, "timestamp": f"2026-01-01 0{hour}:00", "path": f"{camera}-{hour}.jpg"}
                for camera in ("A", "B")
                for hour in range(4)
            ]
        )
        sample = limit_index(index, 4)
        self.assertEqual(len(sample), 4)
        self.assertEqual(sample.groupby("camera_id").size().to_dict(), {"A": 2, "B": 2})
        self.assertEqual(sample.groupby("camera_id")["timestamp"].nunique().to_dict(), {"A": 2, "B": 2})


class ShardTests(unittest.TestCase):
    def test_splits_camera_folders_into_ordered_shards_of_twenty(self):
        index = pd.DataFrame(
            [
                {"camera_id": str(camera), "timestamp": f"2026-01-01 0{hour}:00", "path": f"{camera}/{hour}.jpg"}
                for camera in range(45)
                for hour in range(2)
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = split_index(index, root, cameras_per_shard=20)
            counts = manifest.groupby("shard_id")["camera_id"].nunique().to_dict()
            shard_paths = [
                pd.read_csv(root / f"shard_{shard:02d}" / "images_index.csv")["path"].tolist()
                for shard in range(1, 4)
            ]
        self.assertEqual(counts, {"01": 20, "02": 20, "03": 5})
        self.assertEqual(sum(map(len, shard_paths)), len(index))
        self.assertEqual(len(set().union(*map(set, shard_paths))), len(index))

    def test_worker_clean_stage_writes_outputs_to_its_shard(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            shard_dir = root / "shard_01"
            image_root = root / "images"
            image_root.mkdir()
            shard_dir.mkdir()
            Image.new("RGB", (4, 4), "red").save(image_root / "frame.jpg")
            pd.DataFrame(
                [{"camera_id": "A", "timestamp": "2026-01-01", "path": "frame.jpg"}]
            ).to_csv(shard_dir / "images_index.csv", index=False)
            with patch("src.partition.run_shard.RAW_IMAGES", image_root):
                run_shard(shard_dir, stage="clean")
            cleaned = pd.read_csv(shard_dir / "clean_images_index.csv")
            rejected = pd.read_csv(shard_dir / "rejected_images.csv")
        self.assertEqual(cleaned["path"].tolist(), ["frame.jpg"])
        self.assertTrue(rejected.empty)

    def test_merges_complete_nonoverlapping_shard_outputs(self):
        index = pd.DataFrame(
            [
                {"camera_id": str(camera), "timestamp": f"2026-01-01 0{hour}:00", "path": f"{camera}/{hour}.jpg"}
                for camera in range(3)
                for hour in range(2)
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            shards_dir = root / "shards"
            split_index(index, shards_dir, cameras_per_shard=2)
            for shard_dir in sorted(shards_dir.glob("shard_*")):
                shard_index = pd.read_csv(shard_dir / "images_index.csv")
                shard_index.to_csv(shard_dir / "clean_images_index.csv", index=False)
                pd.DataFrame(columns=[*shard_index.columns, "reason"]).to_csv(
                    shard_dir / "rejected_images.csv", index=False
                )
                detections = shard_index.assign(
                    car=1,
                    motorcycle=0,
                    bus=0,
                    truck=0,
                    vehicle_count=1,
                    congestion_level="low",
                )
                detections.to_csv(shard_dir / "detections.csv", index=False)
            merged = merge_shards(shards_dir, root / "combined")
            output = pd.read_csv(root / "combined" / "detections.csv")
        self.assertEqual(len(merged["detections"]), len(index))
        self.assertEqual(output["path"].nunique(), len(index))

    def test_merge_rejects_missing_detection_rows(self):
        index = pd.DataFrame(
            [{"camera_id": "A", "timestamp": "2026-01-01", "path": "A/1.jpg"}]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            split_index(index, root / "shards", cameras_per_shard=20)
            shard = root / "shards" / "shard_01"
            index.to_csv(shard / "clean_images_index.csv", index=False)
            pd.DataFrame(columns=["camera_id", "timestamp", "path", "reason"]).to_csv(
                shard / "rejected_images.csv", index=False
            )
            pd.DataFrame(columns=["camera_id", "timestamp", "path"]).to_csv(
                shard / "detections.csv", index=False
            )
            with self.assertRaisesRegex(ValueError, "detection paths"):
                merge_shards(root / "shards", root / "combined")


class DetectionTests(unittest.TestCase):
    def test_counts_only_the_requested_vehicle_classes(self):
        class FakeModel:
            def predict(self, **kwargs):
                return iter([SimpleNamespace(boxes=SimpleNamespace(cls=SimpleNamespace(
                    tolist=lambda: [2, 3, 5, 7, 2, 0]
                )))])

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "frame.jpg").touch()
            index = pd.DataFrame(
                [{"camera_id": "A", "timestamp": "2026-01-01 08:00", "path": "frame.jpg"}]
            )
            result = detect(index, FakeModel(), root)

        row = result.iloc[0]
        self.assertEqual(
            [row["car"], row["motorcycle"], row["bus"], row["truck"], row["vehicle_count"]],
            [2, 1, 1, 1, 5],
        )
        self.assertEqual(row["congestion_level"], "low")

    def test_slice_shard_splits_rows_disjointly(self):
        index = pd.DataFrame({"path": [f"img_{i}.jpg" for i in range(7)]})
        shards = [slice_shard(index, i, 3)["path"].tolist() for i in range(3)]
        self.assertEqual(shards[0], ["img_0.jpg", "img_3.jpg", "img_6.jpg"])
        self.assertEqual(shards[1], ["img_1.jpg", "img_4.jpg"])
        self.assertEqual(shards[2], ["img_2.jpg", "img_5.jpg"])


class MergeTests(unittest.TestCase):
    def test_joins_hourly_weather_and_holiday_without_changing_image_timestamp(self):
        detections = pd.DataFrame(
            [{"camera_id": "A", "timestamp": "2026-01-01 06:20:00", "vehicle_count": 8}]
        )
        cameras = pd.DataFrame(
            [{"camera_id": "A", "latitude": 13.75, "longitude": 100.5, "ip_address": "192.0.2.1"}]
        )
        weather = pd.DataFrame(
            [
                {
                    "camera_id": "A",
                    "timestamp": "2026-01-01 06:00:00",
                    "precipitation_mm": 1.2,
                    "pm2_5_ug_m3": 14.0,
                }
            ]
        )
        holidays = pd.DataFrame([{"date": "2026-01-01", "holiday_name": "New Year"}])
        merged = merge_data(detections, cameras=cameras, weather=weather, holidays=holidays)
        self.assertEqual(merged.loc[0, "timestamp"], pd.Timestamp("2026-01-01 06:20:00"))
        self.assertEqual(merged.loc[0, "precipitation_mm"], 1.2)
        self.assertEqual(merged.loc[0, "pm2_5_ug_m3"], 14.0)
        self.assertTrue(merged.loc[0, "is_holiday"])
        self.assertNotIn("ip_address", merged.columns)


class WeatherTests(unittest.TestCase):
    def test_fetches_weather_and_air_quality_by_camera_hour(self):
        class FakeResponse:
            def __init__(self, payload):
                self.payload = payload

            def raise_for_status(self):
                pass

            def json(self):
                return self.payload

        class FakeSession:
            def __init__(self):
                self.urls = []

            def get(self, url, **kwargs):
                self.urls.append(url)
                if url == ARCHIVE_URL:
                    return FakeResponse(
                        {
                            "hourly": {
                                "time": ["2026-01-01T08:00"],
                                "temperature_2m": [25.0],
                                "precipitation": [0.5],
                            }
                        }
                    )
                return FakeResponse(
                    {
                        "hourly": {
                            "time": ["2026-01-01T08:00"],
                            "pm2_5": [12.0],
                            "pm10": [18.0],
                        }
                    }
                )

        session = FakeSession()
        detections = pd.DataFrame(
            [{"camera_id": "A", "timestamp": "2026-01-01 08:10:00"}]
        )
        cameras = pd.DataFrame(
            [{"camera_id": "A", "latitude": 13.75, "longitude": 100.5}]
        )
        weather = fetch_weather(detections, cameras, session=session)
        self.assertEqual(set(session.urls), {ARCHIVE_URL, AIR_QUALITY_URL})
        self.assertEqual(weather.loc[0, "pm2_5_ug_m3"], 12.0)
        self.assertEqual(weather.loc[0, "precipitation_mm"], 0.5)


class AnalysisTests(unittest.TestCase):
    def test_writes_hourly_peak_and_rain_summaries(self):
        data = pd.DataFrame(
            [
                {
                    "camera_id": "A",
                    "timestamp": "2026-01-05 08:00:00",
                    "vehicle_count": 10,
                    "precipitation_mm": 1.0,
                    "pm2_5_ug_m3": 10.0,
                    "is_holiday": False,
                },
                {
                    "camera_id": "A",
                    "timestamp": "2026-01-05 09:00:00",
                    "vehicle_count": 6,
                    "precipitation_mm": 0.0,
                    "pm2_5_ug_m3": 6.0,
                    "is_holiday": False,
                },
                {
                    "camera_id": "B",
                    "timestamp": "2026-01-05 08:00:00",
                    "vehicle_count": 20,
                    "precipitation_mm": 1.0,
                    "pm2_5_ug_m3": 20.0,
                    "is_holiday": False,
                },
                {
                    "camera_id": "B",
                    "timestamp": "2026-01-05 09:00:00",
                    "vehicle_count": 15,
                    "precipitation_mm": 0.0,
                    "pm2_5_ug_m3": 15.0,
                    "is_holiday": False,
                },
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = analyze(data, Path(temp_dir))
            peak = pd.read_csv(Path(temp_dir) / "camera_peak_hours.csv")
            rain = pd.read_csv(Path(temp_dir) / "rain_comparison.csv")
            clusters = pd.read_csv(Path(temp_dir) / "camera_clusters.csv")
            air_quality = pd.read_csv(Path(temp_dir) / "air_quality_correlations.csv")
        self.assertEqual(peak.loc[0, "peak_hour"], 8)
        self.assertCountEqual(rain["rain_status"].tolist(), ["rain", "no_rain"])
        self.assertEqual(len(outputs["hourly_patterns"]), 4)
        self.assertEqual(len(clusters), 2)
        self.assertEqual(set(air_quality["pollutant"]), {"pm2_5_ug_m3"})


if __name__ == "__main__":
    unittest.main()
