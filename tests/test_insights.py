import unittest

import numpy as np
import pandas as pd

from src.analysis.insights import (
    camera_rankings,
    evening_vehicle_mix,
    rank_stability,
    vehicle_mix_by_hour,
    weekend_by_period,
)


def frame(seed=0):
    """Two weeks, 6 cameras: weekend loses half its rush-hour traffic, trucks vanish after 19:00."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(14):
        date = pd.Timestamp("2026-01-05") + pd.Timedelta(days=day)  # starts on a Monday
        weekend = date.day_of_week >= 5
        for camera in range(6):
            level = 4 + 3 * camera  # camera 5 is always busiest
            for hour in range(6, 22):
                rush = hour in (6, 7, 8, 15, 16, 17, 18)
                cars = level * (0.5 if weekend and rush else 1.0) + rng.uniform(-0.3, 0.3)
                trucks = 0 if hour >= 19 else 2
                rows.append(
                    {
                        "camera_id": camera,
                        "timestamp": date + pd.Timedelta(hours=hour),
                        "hour": hour,
                        "is_weekend": weekend,
                        "car": cars,
                        "motorcycle": 1,
                        "bus": 0,
                        "truck": trucks,
                        "vehicle_count": cars + 1 + trucks,
                        "congestion_level": "moderate" if cars + 1 + trucks > 10 else "low",
                        "location_en": f"Road  {camera}",
                    }
                )
    return pd.DataFrame(rows)


class InsightTests(unittest.TestCase):
    def test_weekend_drop_only_in_rush_hours(self):
        periods = weekend_by_period(frame(), bootstrap_samples=200).set_index("period")
        self.assertAlmostEqual(periods.loc["midday", "pct_change"], 0, delta=3)
        self.assertLess(periods.loc["morning", "pct_change"], -30)
        self.assertLess(periods.loc["evening", "ci95_high"], -20)
        self.assertNotIn("21", periods["hours"].str.cat())

    def test_weekend_by_period_empty_without_weekends(self):
        weekdays = frame().query("not is_weekend")
        self.assertTrue(weekend_by_period(weekdays).empty)

    def test_evening_mix_counts_cameras_with_a_drop(self):
        evening = evening_vehicle_mix(frame()).set_index("vehicle_class")
        self.assertEqual(evening.loc["truck", "evening_share_pct"], 0)
        self.assertEqual(evening.loc["truck", "cameras_lower_in_evening"], 6)
        self.assertGreater(evening.loc["car", "change_pp"], 0)
        mix = vehicle_mix_by_hour(frame())
        np.testing.assert_allclose(mix[["car", "motorcycle", "bus", "truck"]].sum(axis=1), 100)
        self.assertEqual(mix["hour"].max(), 20)

    def test_rankings_and_stability(self):
        rankings = camera_rankings(frame())
        self.assertEqual(rankings.iloc[0]["camera_id"], 5)
        self.assertEqual(rankings.iloc[0]["location"], "Road 5")  # whitespace collapsed
        self.assertEqual(list(rankings["rank"]), list(range(1, 7)))
        stability = rank_stability(frame())
        self.assertGreater(stability["mean_spearman"], 0.95)
        self.assertEqual(stability["date_pairs"], 14 * 13 // 2)


if __name__ == "__main__":
    unittest.main()
