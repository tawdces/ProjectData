"""Stage 6 - derive time, weather, and camera-cluster summaries."""
import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config import ANALYTICS, PROCESSED


def analyze(data: pd.DataFrame, output_dir: Path):
    required = {"camera_id", "timestamp", "vehicle_count"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Analytics data is missing columns: {', '.join(sorted(missing))}")
    if data.empty:
        raise ValueError("Analytics data contains no rows.")

    frame = data.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "vehicle_count"])
    if frame.empty:
        raise ValueError("Analytics data contains no valid timestamps or vehicle counts.")
    frame["hour"] = frame["timestamp"].dt.hour
    frame["is_weekend"] = frame["timestamp"].dt.dayofweek >= 5
    if "is_holiday" not in frame:
        frame["is_holiday"] = False

    hourly = (
        frame.groupby(["camera_id", "hour"], as_index=False)["vehicle_count"]
        .mean()
        .rename(columns={"vehicle_count": "mean_vehicle_count"})
    )
    hourly.to_csv(output_dir / "hourly_patterns.csv", index=False)

    frame["day_type"] = "workday"
    frame.loc[frame["is_weekend"], "day_type"] = "weekend"
    frame.loc[frame["is_holiday"].fillna(False), "day_type"] = "holiday"
    day_type = (
        frame.groupby(["camera_id", "day_type"], as_index=False)["vehicle_count"]
        .mean()
        .rename(columns={"vehicle_count": "mean_vehicle_count"})
    )
    day_type.to_csv(output_dir / "day_type_comparison.csv", index=False)

    if "precipitation_mm" in frame:
        weather_rows = frame.dropna(subset=["precipitation_mm"]).copy()
        weather_rows["rain_status"] = weather_rows["precipitation_mm"].gt(0).map(
            {True: "rain", False: "no_rain"}
        )
        rain = (
            weather_rows.groupby("rain_status", as_index=False)["vehicle_count"]
            .agg(["mean", "count"])
            .reset_index()
            .rename(columns={"mean": "mean_vehicle_count", "count": "image_count"})
        )
    else:
        rain = pd.DataFrame(columns=["rain_status", "mean_vehicle_count", "image_count"])
    rain.to_csv(output_dir / "rain_comparison.csv", index=False)

    air_quality_rows = []
    for column in ("pm2_5_ug_m3", "pm10_ug_m3"):
        if column not in frame:
            continue
        pollutant_data = frame.dropna(subset=[column])
        for camera_id, camera_data in pollutant_data.groupby("camera_id"):
            paired = camera_data[[column, "vehicle_count"]]
            correlation = paired[column].corr(paired["vehicle_count"])
            air_quality_rows.append(
                {
                    "camera_id": camera_id,
                    "pollutant": column,
                    "pearson_r": correlation,
                    "image_count": len(paired),
                }
            )
    air_quality = pd.DataFrame(
        air_quality_rows,
        columns=["camera_id", "pollutant", "pearson_r", "image_count"],
    )
    air_quality.to_csv(output_dir / "air_quality_correlations.csv", index=False)

    profiles = hourly.pivot(index="camera_id", columns="hour", values="mean_vehicle_count")
    profiles = profiles.reindex(columns=range(24)).apply(lambda col: col.fillna(col.mean()), axis=0)
    profiles = profiles.fillna(0)
    if len(profiles) >= 2:
        try:
            from sklearn.cluster import KMeans
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            raise RuntimeError("scikit-learn is required for camera clustering; install requirements.") from exc
        cluster_count = min(4, len(profiles))
        scaled = StandardScaler().fit_transform(profiles)
        labels = KMeans(n_clusters=cluster_count, random_state=42, n_init=10).fit_predict(scaled)
        clusters = pd.DataFrame({"camera_id": profiles.index, "cluster": labels})
    else:
        clusters = pd.DataFrame({"camera_id": profiles.index, "cluster": [0]})
    clusters.to_csv(output_dir / "camera_clusters.csv", index=False)

    peak = (
        frame.groupby(["camera_id", "hour"], as_index=False)["vehicle_count"]
        .mean()
        .sort_values(["camera_id", "vehicle_count"], ascending=[True, False])
        .groupby("camera_id", as_index=False)
        .first()
        .rename(columns={"hour": "peak_hour", "vehicle_count": "mean_vehicle_count"})
    )
    peak.to_csv(output_dir / "camera_peak_hours.csv", index=False)

    traffy = traffy_correlations(frame)
    traffy.to_csv(output_dir / "traffy_correlations.csv", index=False)
    return {
        "hourly_patterns": hourly,
        "day_type_comparison": day_type,
        "rain_comparison": rain,
        "air_quality_correlations": air_quality,
        "camera_clusters": clusters,
        "camera_peak_hours": peak,
        "traffy_correlations": traffy,
    }


def traffy_correlations(frame: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation, across cameras, of mean vehicles vs. nearby complaint counts."""
    columns = ["feature", "spearman_r", "camera_count", "mean_complaints"]
    features = [column for column in frame.columns if column.startswith("traffy_")]
    if not features:
        return pd.DataFrame(columns=columns)
    per_camera = frame.groupby("camera_id").agg(
        mean_vehicle_count=("vehicle_count", "mean"), **{f: (f, "first") for f in features}
    )
    rows = []
    for feature in features:
        paired = per_camera[["mean_vehicle_count", feature]].dropna()
        ranked = paired.rank()
        r = (
            ranked["mean_vehicle_count"].corr(ranked[feature])
            if len(paired) >= 3 and paired[feature].nunique() > 1
            else float("nan")
        )
        rows.append(
            {
                "feature": feature,
                "spearman_r": r,
                "camera_count": len(paired),
                "mean_complaints": paired[feature].mean(),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ANALYTICS)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED)
    args = parser.parse_args()
    if not args.input.is_file():
        sys.exit(f"Analytics table not found: {args.input}. Run `make merge` first.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = analyze(pd.read_csv(args.input), args.output_dir)
    print(f"wrote analysis tables: {', '.join(outputs)}")


if __name__ == "__main__":
    main()
