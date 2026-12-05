import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.analysis.analyze import analyze
from src.external.traffy import (
    TRAFFY_URL,
    camera_complaint_features,
    classify,
    fetch_tickets,
)
from src.merge.merge import merge_data


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeSession:
    """Serves two pages of tickets, then an empty page."""

    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def get(self, url, params=None, **kwargs):
        self.calls.append((url, dict(params or {})))
        page = params["offset"] // params["limit"]
        results = self.pages[page] if page < len(self.pages) else []
        total = sum(len(p) for p in self.pages)
        return FakeResponse({"total": total, "results": results})


def _ticket(ticket_id, timestamp, lon, lat, description, state="เสร็จสิ้น"):
    return {
        "ticket_id": ticket_id,
        "timestamp": timestamp,
        "coords": [str(lon), str(lat)],
        "description": description,
        "state": state,
        "address": "Bangkok",
        "photo_url": "https://example.invalid/photo.jpg",
    }


class ClassifyTests(unittest.TestCase):
    def test_classifies_thai_descriptions_by_keyword(self):
        self.assertEqual(classify("รถติดมากหน้าปากซอย"), "traffic")
        self.assertEqual(classify("ไฟจราจรเสีย ไม่ทำงาน"), "traffic")
        self.assertEqual(classify("น้ำท่วมขังหลังฝนตก"), "flooding")
        self.assertEqual(classify("ถนนเป็นหลุมใหญ่"), "road_surface")
        self.assertEqual(classify("รถจอดกีดขวางทางเข้า"), "obstruction")
        self.assertEqual(classify("ไฟถนนดับทั้งซอย"), "streetlight")
        self.assertEqual(classify("ทางเท้าชำรุด"), "sidewalk")
        self.assertEqual(classify("เสียงดังรบกวน"), "other")
        self.assertEqual(classify(None), "other")


class FetchTests(unittest.TestCase):
    def test_paginates_converts_to_bangkok_time_and_drops_free_text(self):
        pages = [
            [
                # 2026-08-24 17:30 UTC is 2026-08-25 00:30 in Bangkok: inside the range.
                _ticket("T1", "2026-08-24 17:30:00+00", 100.5, 13.75, "รถติด"),
                # 2026-08-24 16:00 UTC is 2026-08-24 23:00 in Bangkok: before the range.
                _ticket("T2", "2026-08-24 16:00:00+00", 100.5, 13.75, "รถติด"),
            ],
            [_ticket("T3", "2026-08-26 03:00:00.5+00", 100.6, 13.80, "น้ำท่วม")],
        ]
        session = FakeSession(pages)
        tickets = fetch_tickets("2026-08-25", "2026-08-26", session=session, page_size=2)

        self.assertTrue(all(url == TRAFFY_URL for url, _ in session.calls))
        self.assertEqual(sorted(tickets["ticket_id"]), ["T1", "T3"])
        t1 = tickets.set_index("ticket_id").loc["T1"]
        self.assertEqual(pd.Timestamp(t1["timestamp"]), pd.Timestamp("2026-08-25 00:30:00"))
        self.assertEqual(t1["category"], "traffic")
        self.assertAlmostEqual(t1["latitude"], 13.75)
        self.assertAlmostEqual(t1["longitude"], 100.5)
        # Free text and photos can hold personal details; they are not kept.
        for column in ("description", "photo_url", "address"):
            self.assertNotIn(column, tickets.columns)


class CameraFeatureTests(unittest.TestCase):
    def test_counts_tickets_by_category_within_radius(self):
        cameras = pd.DataFrame(
            [
                {"camera_id": 1, "latitude": 13.7500, "longitude": 100.5000},
                {"camera_id": 2, "latitude": 13.9000, "longitude": 100.9000},
            ]
        )
        tickets = pd.DataFrame(
            [
                # ~110 m north of camera 1.
                {"ticket_id": "a", "latitude": 13.7510, "longitude": 100.5000, "category": "traffic"},
                # ~330 m east of camera 1.
                {"ticket_id": "b", "latitude": 13.7500, "longitude": 100.5031, "category": "flooding"},
                # ~1.1 km away from camera 1: outside a 500 m radius.
                {"ticket_id": "c", "latitude": 13.7600, "longitude": 100.5000, "category": "traffic"},
            ]
        )
        features = camera_complaint_features(tickets, cameras, radius_m=500).set_index("camera_id")

        self.assertEqual(features.loc[1, "traffy_total_500m"], 2)
        self.assertEqual(features.loc[1, "traffy_traffic_500m"], 1)
        self.assertEqual(features.loc[1, "traffy_flooding_500m"], 1)
        self.assertEqual(features.loc[2, "traffy_total_500m"], 0)
        self.assertEqual(features.loc[2, "traffy_traffic_500m"], 0)


class MergeAndAnalyzeTests(unittest.TestCase):
    def test_merge_joins_camera_complaints_and_analyze_correlates_them(self):
        detections = pd.DataFrame(
            [
                {"camera_id": cam, "timestamp": f"2026-08-25 0{hour}:00:00", "vehicle_count": count}
                for cam, count in ((1, 2), (2, 5), (3, 9))
                for hour in (8, 9)
            ]
        )
        traffy = pd.DataFrame(
            [
                {"camera_id": 1, "traffy_total_500m": 1, "traffy_traffic_500m": 0},
                {"camera_id": 2, "traffy_total_500m": 4, "traffy_traffic_500m": 1},
                {"camera_id": 3, "traffy_total_500m": 9, "traffy_traffic_500m": 3},
            ]
        )
        merged = merge_data(detections, traffy=traffy)
        self.assertEqual(merged.loc[merged["camera_id"] == 3, "traffy_total_500m"].iloc[0], 9)

        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = analyze(merged, Path(temp_dir))
            saved = pd.read_csv(Path(temp_dir) / "traffy_correlations.csv")
        self.assertIn("traffy_correlations", outputs)
        total = saved.set_index("feature").loc["traffy_total_500m"]
        self.assertAlmostEqual(total["spearman_r"], 1.0)
        self.assertEqual(total["camera_count"], 3)


if __name__ == "__main__":
    unittest.main()
