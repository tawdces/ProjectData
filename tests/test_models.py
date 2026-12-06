import unittest

import numpy as np
import pandas as pd

from src.analysis.brightness import brightness_check, image_luminance
from src.analysis.models import (
    camera_hour_cells,
    cluster_profiles,
    cluster_validation,
    count_regression,
    fit_clusters,
    hourly_profiles,
    local_hotspots,
    shape_profiles,
    spatial_autocorrelation,
)


def synthetic_frame(seed=0, weekend_ratio=0.75, rain_ratio=1.0, dates=14, cameras=12):
    """Images at cameras over several weeks with known weekend and rain effects."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-05")  # a Monday
    rows = []
    camera_levels = rng.uniform(3, 15, cameras)
    for day in range(dates):
        date = start + pd.Timedelta(days=day)
        weekend = date.day_of_week >= 5
        for camera in range(cameras):
            for hour in range(6, 21):
                rain = rng.random() < 0.4
                mean = camera_levels[camera] * (1.3 if hour in (8, 17) else 1.0)
                mean *= weekend_ratio if weekend else 1.0
                mean *= rain_ratio if rain else 1.0
                for minute in (5, 25, 45):
                    count = rng.negative_binomial(10, 10 / (10 + mean))
                    rows.append(
                        {
                            "camera_id": f"C{camera}",
                            "timestamp": date + pd.Timedelta(hours=hour, minutes=minute),
                            "vehicle_count": count,
                            "precipitation_mm": 2.0 if rain else 0.0,
                            "is_holiday": False,
                        }
                    )
    frame = pd.DataFrame(rows)
    frame["hour"] = frame["timestamp"].dt.hour
    frame["is_weekend"] = frame["timestamp"].dt.day_of_week >= 5
    return frame


class CountRegressionTests(unittest.TestCase):
    def test_cells_use_images_as_exposure_and_drop_sparse_hour(self):
        frame = synthetic_frame(dates=2, cameras=2)
        late = frame.iloc[[0]].copy()
        late["timestamp"] = late["timestamp"] + pd.Timedelta(hours=15)
        late["hour"] = 21
        cells = camera_hour_cells(pd.concat([frame, late], ignore_index=True))
        self.assertTrue((cells["images"] == 3).all())
        self.assertEqual(cells["hour"].max(), 20)

    def test_recovers_weekend_rate_ratio(self):
        effects, lodo, reason = count_regression(synthetic_frame())
        self.assertIsNone(reason)
        weekend = effects.query("model == 'any_rain' and term == 'weekend'").iloc[0]
        self.assertAlmostEqual(weekend["rate_ratio"], 0.75, delta=0.05)
        self.assertLess(weekend["ci95_low"], weekend["rate_ratio"])
        self.assertGreater(weekend["ci95_high"], weekend["rate_ratio"])
        rain = effects.query("model == 'any_rain' and term == 'rain'").iloc[0]
        self.assertLess(rain["ci95_low"], 1.0)
        self.assertGreater(rain["ci95_high"], 1.0)
        self.assertEqual(lodo["dropped_date"].nunique(), 14)

    def test_skips_with_reason_when_one_date(self):
        effects, lodo, reason = count_regression(synthetic_frame(dates=1, cameras=3))
        self.assertTrue(effects.empty)
        self.assertIn("two dates", reason)


class ClusterValidationTests(unittest.TestCase):
    def test_separated_groups_are_stable_and_profiled(self):
        # Two clearly different daily shapes: morning-peak vs. evening-peak cameras.
        rng = np.random.default_rng(1)
        rows = []
        for camera in range(10):
            for hour in range(6, 21):
                morning = camera < 5
                level = 20 if (morning and hour < 12) or (not morning and hour >= 15) else 4
                for day in range(4):
                    rows.append(
                        {
                            "camera_id": f"K{camera}",
                            "timestamp": pd.Timestamp("2026-01-05") + pd.Timedelta(days=day, hours=hour),
                            "vehicle_count": level + rng.normal(0, 0.5),
                            "is_weekend": False,
                            "location_en": f"Road {camera}",
                        }
                    )
        frame = pd.DataFrame(rows)
        frame["hour"] = frame["timestamp"].dt.hour
        profiles = hourly_profiles(frame)
        validation, quality = cluster_validation(frame, profiles, chosen_k=2, k_values=range(2, 5), resamples=10)
        best = validation.loc[validation["silhouette"].idxmax()]
        self.assertEqual(best["k"], 2)
        chosen = validation.query("chosen").iloc[0]
        self.assertAlmostEqual(chosen["date_bootstrap_ari_mean"], 1.0)
        self.assertAlmostEqual(chosen["camera_subsample_ari_mean"], 1.0)
        self.assertTrue((quality["date_bootstrap_stability"] == 1.0).all())

        clusters = pd.DataFrame({"camera_id": profiles.index, "cluster": fit_clusters(profiles, 2)})
        clusters = clusters.merge(quality, on="camera_id")
        summary = cluster_profiles(frame, clusters)
        self.assertEqual(sorted(summary["cameras"]), [5, 5])
        self.assertCountEqual(summary["am_peak_hour"].notna().tolist(), [True, True])
        self.assertIn("Road", summary.iloc[0]["example_locations"])


class ShapeClusterTests(unittest.TestCase):
    def frame(self):
        """Morning-peak and evening-peak cameras, each at mixed traffic levels."""
        rng = np.random.default_rng(2)
        rows = []
        for camera in range(12):
            morning = camera % 2 == 0
            level = (2, 5, 10, 20, 40, 80)[camera // 2]
            for day in range(4):
                for hour in range(6, 21):
                    peak = (morning and hour in (7, 8, 9)) or (not morning and hour in (16, 17, 18))
                    rows.append(
                        {
                            "camera_id": f"M{camera}",
                            "timestamp": pd.Timestamp("2026-01-05") + pd.Timedelta(days=day, hours=hour),
                            "vehicle_count": level * (2.0 if peak else 1.0) * rng.uniform(0.95, 1.05),
                            "is_weekend": False,
                        }
                    )
        frame = pd.DataFrame(rows)
        frame["hour"] = frame["timestamp"].dt.hour
        return frame

    def test_groups_by_timing_not_level(self):
        frame = self.frame()
        profiles = hourly_profiles(frame)
        shapes = shape_profiles(profiles)
        self.assertEqual(list(shapes.columns), list(range(6, 21)))
        np.testing.assert_allclose(shapes.mean(axis=1), 1.0)
        validation, _ = cluster_validation(
            frame, profiles, None, k_values=range(2, 5), resamples=5,
            transform=shape_profiles, standardize=False,
        )
        self.assertEqual(int(validation.query("chosen")["k"].iloc[0]), 2)
        labels = fit_clusters(profiles, 2, transform=shape_profiles, standardize=False)
        morning = np.array([int(c[1:]) % 2 == 0 for c in profiles.index])
        self.assertEqual(len(set(labels[morning])), 1)
        self.assertEqual(len(set(labels[~morning])), 1)
        self.assertNotEqual(labels[morning][0], labels[~morning][0])


class BrightnessTests(unittest.TestCase):
    def test_luminance_of_generated_images(self):
        import tempfile
        from pathlib import Path

        from PIL import Image

        with tempfile.TemporaryDirectory() as temp_dir:
            dark, bright = Path(temp_dir) / "dark.jpg", Path(temp_dir) / "bright.jpg"
            Image.new("RGB", (320, 180), (20, 20, 20)).save(dark)
            Image.new("RGB", (320, 180), (220, 220, 220)).save(bright)
            self.assertLess(image_luminance(dark), 30)
            self.assertGreater(image_luminance(bright), 200)
            self.assertTrue(np.isnan(image_luminance(Path(temp_dir) / "missing.jpg")))

    def test_check_detects_darkness_artefact(self):
        # Detections track luminance within each camera-hour in the evening.
        rng = np.random.default_rng(4)
        rows = []
        for camera in range(20):
            for day in range(6):
                for hour in (12, 13, 15, 16, 17, 18, 19, 20):
                    luminance = rng.uniform(40, 160) if hour >= 18 else rng.uniform(110, 130)
                    count = 10 + (luminance - 100) / 10 if hour >= 18 else 10 + rng.normal()
                    rows.append({"camera_id": camera, "hour": hour, "date": day,
                                 "luminance": luminance, "vehicle_count": count})
        samples = pd.DataFrame(rows)
        checks = brightness_check(samples, samples).set_index("check")
        self.assertGreater(checks.loc["within_camera_evening", "spearman_r"], 0.9)
        self.assertLess(checks.loc["within_camera_evening", "p_value"], 0.001)


class SpatialTests(unittest.TestCase):
    def cameras(self, values):
        grid = [(13.7 + 0.01 * (i // 6), 100.5 + 0.01 * (i % 6)) for i in range(len(values))]
        return pd.DataFrame(
            {
                "camera_id": [f"S{i}" for i in range(len(values))],
                "latitude": [p[0] for p in grid],
                "longitude": [p[1] for p in grid],
                "mean_vehicle_count": values,
            }
        )

    def test_gradient_is_spatially_clustered(self):
        # Value increases west to east across a 6x6 grid.
        cameras = self.cameras([float(i % 6) for i in range(36)])
        result = spatial_autocorrelation(cameras, k=4, permutations=199).iloc[0]
        self.assertGreater(result["morans_i"], 0.3)
        self.assertLess(result["p_value"], 0.05)
        hotspots = local_hotspots(cameras, k=4, permutations=199)
        east = hotspots.loc[cameras["longitude"] == cameras["longitude"].max()]
        self.assertTrue((east["mean_vehicle_count_cluster"] == "HH").any())

    def test_random_values_are_not_clustered(self):
        values = np.random.default_rng(3).normal(size=36)
        result = spatial_autocorrelation(self.cameras(values), k=4, permutations=199).iloc[0]
        self.assertGreater(result["p_value"], 0.05)


if __name__ == "__main__":
    unittest.main()
