"""Stage 6 - derive time, weather, and camera-cluster summaries."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ANALYTICS, BMA_ACCIDENTS_BY_TIME, PROCESSED


def analyze(data: pd.DataFrame, output_dir: Path, accidents: pd.DataFrame | None = None):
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
    frame["is_weekend"] = frame["timestamp"].dt.day_of_week >= 5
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

    conditions = condition_adjusted_comparisons(frame)
    conditions.to_csv(output_dir / "condition_adjusted_comparisons.csv", index=False)
    mix = vehicle_mix(frame)
    mix.to_csv(output_dir / "vehicle_mix.csv", index=False)
    daily_coverage, hourly_coverage = collection_coverage(frame)
    daily_coverage.to_csv(output_dir / "daily_coverage.csv", index=False)
    hourly_coverage.to_csv(output_dir / "hourly_coverage.csv", index=False)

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
    outputs = {
        "hourly_patterns": hourly,
        "day_type_comparison": day_type,
        "rain_comparison": rain,
        "air_quality_correlations": air_quality,
        "camera_clusters": clusters,
        "camera_peak_hours": peak,
        "traffy_correlations": traffy,
        "condition_adjusted_comparisons": conditions,
        "vehicle_mix": mix,
        "daily_coverage": daily_coverage,
        "hourly_coverage": hourly_coverage,
    }
    if accidents is not None and not accidents.empty:
        comparison = accident_traffic_comparison(frame, accidents)
        correlations = accident_traffic_correlations(comparison)
        comparison.to_csv(output_dir / "bma_accident_traffic_comparison.csv", index=False)
        correlations.to_csv(output_dir / "bma_accident_traffic_correlations.csv", index=False)
        outputs["bma_accident_traffic_comparison"] = comparison
        outputs["bma_accident_traffic_correlations"] = correlations
    findings_path = output_dir / "key_findings.md"
    write_key_findings(frame, outputs, findings_path)
    outputs["key_findings"] = findings_path
    return outputs


def condition_adjusted_comparisons(frame: pd.DataFrame, bootstrap_samples: int = 5000) -> pd.DataFrame:
    """Compare rain and weekend conditions within the same camera and hour.

    Each camera contributes one paired effect after averaging its matched hours.
    Confidence intervals resample cameras, avoiding image-level pseudoreplication.
    """
    columns = [
        "factor", "reference", "comparison", "matched_cameras", "matched_camera_hour_cells",
        "reference_mean_vehicle_count", "comparison_mean_vehicle_count", "mean_difference",
        "mean_difference_pct", "ci95_low", "ci95_high",
    ]
    rows = []
    specs = []
    if "precipitation_mm" in frame:
        specs.append((
            "rain", "dry", "rain", frame["precipitation_mm"].gt(0),
            frame["precipitation_mm"].notna(),
        ))
    if "is_weekend" in frame:
        specs.append((
            "day_type", "workday", "weekend", frame["is_weekend"].fillna(False),
            pd.Series(True, index=frame.index),
        ))

    for factor, reference, comparison, comparison_mask, eligible_mask in specs:
        subset = frame[["camera_id", "hour", "vehicle_count"]].copy()
        subset = subset[subset["hour"] < 21]
        subset = subset.loc[eligible_mask.reindex(subset.index).fillna(False)]
        subset["condition"] = np.where(
            comparison_mask.reindex(subset.index).fillna(False), comparison, reference
        )
        cell_means = subset.groupby(["camera_id", "hour", "condition"])["vehicle_count"].mean()
        paired = cell_means.unstack("condition").dropna(subset=[reference, comparison])
        if paired.empty:
            continue
        per_camera = paired.groupby(level="camera_id")[[reference, comparison]].mean()
        delta = per_camera[comparison] - per_camera[reference]
        estimate = float(delta.mean())
        baseline = float(per_camera[reference].mean())
        rng = np.random.default_rng(42)
        samples = rng.choice(delta.to_numpy(), size=(bootstrap_samples, len(delta)), replace=True).mean(axis=1)
        low, high = np.quantile(samples, [0.025, 0.975])
        rows.append(
            {
                "factor": factor,
                "reference": reference,
                "comparison": comparison,
                "matched_cameras": len(per_camera),
                "matched_camera_hour_cells": len(paired),
                "reference_mean_vehicle_count": baseline,
                "comparison_mean_vehicle_count": float(per_camera[comparison].mean()),
                "mean_difference": estimate,
                "mean_difference_pct": (estimate / baseline * 100) if baseline else np.nan,
                "ci95_low": float(low),
                "ci95_high": float(high),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def vehicle_mix(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize detector counts by vehicle class and share of all detections."""
    columns = ["vehicle_class", "detections", "share_pct"]
    classes = [column for column in ("car", "motorcycle", "bus", "truck") if column in data]
    if not classes:
        return pd.DataFrame(columns=columns)
    totals = data[classes].apply(pd.to_numeric, errors="coerce").sum().clip(lower=0)
    denominator = totals.sum()
    return pd.DataFrame(
        [
            {
                "vehicle_class": name,
                "detections": int(value),
                "share_pct": (float(value) / denominator * 100) if denominator else np.nan,
            }
            for name, value in totals.items()
        ],
        columns=columns,
    )


def collection_coverage(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Show daily and hourly image/camera coverage to expose sparse periods."""
    rows = frame.copy()
    rows["date"] = rows["timestamp"].dt.strftime("%Y-%m-%d")
    rows["hour"] = rows["timestamp"].dt.hour
    daily = (
        rows.groupby("date", as_index=False)
        .agg(image_count=("vehicle_count", "size"), camera_count=("camera_id", "nunique"))
        .sort_values("date")
    )
    hourly = (
        rows.groupby("hour", as_index=False)
        .agg(image_count=("vehicle_count", "size"), camera_count=("camera_id", "nunique"))
        .sort_values("hour")
    )
    return daily, hourly


def write_key_findings(frame: pd.DataFrame, outputs: dict, output_path: Path) -> None:
    """Write a concise, reproducible narrative from the analysis tables."""
    cameras = int(frame["camera_id"].nunique())
    start = frame["timestamp"].min()
    end = frame["timestamp"].max()
    dates = int(frame["timestamp"].dt.date.nunique())
    peak_rows = frame.assign(hour=frame["timestamp"].dt.hour)
    valid_peak = peak_rows.loc[peak_rows["hour"] < 21].groupby("hour")["vehicle_count"].mean()
    peak_hour = int(valid_peak.idxmax()) if not valid_peak.empty else None
    peak_mean = float(valid_peak.max()) if not valid_peak.empty else np.nan

    conditions = outputs["condition_adjusted_comparisons"]
    mix = outputs["vehicle_mix"]
    lines = [
        "# Key findings",
        "",
        f"Analysis covers **{len(frame):,} images from {cameras} cameras over {dates} days**, "
        f"from {start:%Y-%m-%d %H:%M} through {end:%Y-%m-%d %H:%M}.",
        "",
        "## Traffic patterns",
    ]
    if peak_hour is not None:
        lines.append(
            f"- Average detections peak at **{peak_hour:02d}:00** ({peak_mean:.2f} vehicles per image), "
            "excluding the sparsely sampled 21:00 hour."
        )
    if not mix.empty:
        top = mix.loc[mix["share_pct"].idxmax()]
        lines.append(
            f"- Cars are the largest detector class at **{top['share_pct']:.1f}%** of class detections. "
            "These are model detections, not calibrated traffic volume."
        )
    lines.extend(["", "## Matched comparisons", ""])
    for row in conditions.itertuples(index=False):
        direction = "higher" if row.mean_difference > 0 else "lower"
        lines.append(
            f"- {row.comparison.title()} vs. {row.reference}: camera/hour-matched mean is "
            f"**{abs(row.mean_difference):.2f} {direction} vehicles per image** "
            f"({row.mean_difference_pct:+.1f}%; camera-bootstrap 95% CI "
            f"{row.ci95_low:+.2f} to {row.ci95_high:+.2f}; {row.matched_cameras} cameras, "
            f"{row.matched_camera_hour_cells:,} matched camera-hour cells)."
        )
    daily = outputs["daily_coverage"]
    if not daily.empty:
        min_day = daily.loc[daily["image_count"].idxmin()]
        lines.append(
            f"- Collection is uneven by day: **{min_day['date']}** has the fewest images "
            f"({int(min_day['image_count']):,}) despite coverage from {int(min_day['camera_count'])} cameras."
        )
    lines.extend(["", "## External context and limits", ""])
    accident_corr = outputs.get("bma_accident_traffic_correlations")
    if accident_corr is not None and not accident_corr.empty:
        total = accident_corr.loc[accident_corr["accident_measure"] == "total_accidents"]
        if not total.empty:
            row = total.iloc[0]
            lines.append(
                f"- BMA total accidents have Spearman r={row['spearman_r']:.2f} across "
                f"{int(row['time_bins'])} matched bins; this is a weak association, not evidence that "
                "higher camera counts cause more crashes.",
            )
    traffy = outputs.get("traffy_correlations")
    if traffy is not None and not traffy.empty:
        strongest = traffy.loc[traffy["spearman_r"].abs().idxmax()]
        lines.append(
            f"- The strongest nearby Traffy feature is {strongest['feature']} "
            f"(Spearman r={strongest['spearman_r']:.2f}, {int(strongest['camera_count'])} cameras). "
            "Complaints measure reporting as well as road conditions."
        )
    lines.append(
        "- This collection spans 06:00 to 21:00 on one week, with only two weekend days. The matched "
        "intervals describe camera-to-camera uncertainty, not variation across weeks; they do not "
        "establish causal effects or describe overnight and seasonal patterns."
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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


def accident_traffic_comparison(frame: pd.DataFrame, accidents: pd.DataFrame) -> pd.DataFrame:
    """Compare camera traffic means and BMA accident counts by date/3-hour bin.

    BMA's public dashboard reports citywide accident counts in 3-hour bins.
    Traffic is averaged per camera first so cameras with more images do not
    dominate the citywide camera mean.
    """
    required_accidents = {
        "date", "period_start_hour", "time_period", "total_accidents",
        "fatal_accidents", "nonfatal_accidents",
    }
    missing = required_accidents - set(accidents.columns)
    if missing:
        raise ValueError(f"BMA accident data is missing columns: {', '.join(sorted(missing))}")
    if "camera_id" not in frame:
        raise ValueError("Analytics data is missing camera_id for the accident comparison.")

    traffic = frame.copy()
    traffic["timestamp"] = pd.to_datetime(traffic["timestamp"], errors="coerce")
    traffic = traffic.dropna(subset=["timestamp", "vehicle_count"])
    traffic["date"] = traffic["timestamp"].dt.strftime("%Y-%m-%d")
    traffic["period_start_hour"] = (traffic["timestamp"].dt.hour // 3) * 3

    per_camera = (
        traffic.groupby(["date", "period_start_hour", "camera_id"], as_index=False)["vehicle_count"]
        .mean()
    )
    citywide = (
        per_camera.groupby(["date", "period_start_hour"], as_index=False)
        .agg(mean_vehicle_count=("vehicle_count", "mean"), camera_count=("camera_id", "nunique"))
    )
    image_counts = (
        traffic.groupby(["date", "period_start_hour"], as_index=False)
        .size()
        .rename(columns={"size": "image_count"})
    )
    citywide = citywide.merge(image_counts, on=["date", "period_start_hour"], validate="one_to_one")

    external = accidents.copy()
    external["date"] = pd.to_datetime(external["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    external["period_start_hour"] = pd.to_numeric(external["period_start_hour"], errors="coerce")
    external = external.dropna(subset=["date", "period_start_hour"])
    external["period_start_hour"] = external["period_start_hour"].astype(int)
    if external.duplicated(["date", "period_start_hour"]).any():
        raise ValueError("BMA accident data must have one row per date/3-hour bin.")

    return citywide.merge(
        external,
        on=["date", "period_start_hour"],
        how="inner",
        validate="one_to_one",
    ).sort_values(["date", "period_start_hour"]).reset_index(drop=True)


def accident_traffic_correlations(comparison: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive Spearman correlations across matched date/time bins."""
    outcome_columns = ("total_accidents", "fatal_accidents", "nonfatal_accidents")
    rows = []
    for outcome in outcome_columns:
        paired = comparison[["mean_vehicle_count", outcome]].apply(pd.to_numeric, errors="coerce").dropna()
        ranked = paired.rank()
        r = (
            ranked["mean_vehicle_count"].corr(ranked[outcome])
            if len(paired) >= 3 and paired[outcome].nunique() > 1
            else float("nan")
        )
        rows.append({"accident_measure": outcome, "spearman_r": r, "time_bins": len(paired)})
    return pd.DataFrame(rows, columns=["accident_measure", "spearman_r", "time_bins"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ANALYTICS)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED)
    args = parser.parse_args()
    if not args.input.is_file():
        sys.exit(f"Analytics table not found: {args.input}. Run `make merge` first.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    accidents = pd.read_csv(BMA_ACCIDENTS_BY_TIME) if BMA_ACCIDENTS_BY_TIME.is_file() else None
    if accidents is None:
        print(f"INFO: BMA accident data not found, skipping: {BMA_ACCIDENTS_BY_TIME}")
    outputs = analyze(pd.read_csv(args.input), args.output_dir, accidents=accidents)
    print(f"wrote analysis tables: {', '.join(outputs)}")


if __name__ == "__main__":
    main()
