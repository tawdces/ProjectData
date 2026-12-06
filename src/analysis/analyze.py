"""Stage 6 - derive time, weather, and camera-cluster summaries."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.brightness import brightness_check, camera_brightness
from src.analysis.insights import (
    camera_rankings,
    evening_vehicle_mix,
    rank_stability,
    vehicle_mix_by_hour,
    weekend_by_period,
)
from src.analysis.models import (
    camera_level_table,
    cluster_profiles,
    cluster_validation,
    count_regression,
    fit_clusters,
    hourly_profiles,
    local_hotspots,
    shape_profiles,
    spatial_autocorrelation,
)
from src.config import ANALYTICS, BMA_ACCIDENTS_BY_TIME, IMAGE_LUMINANCE, PROCESSED, REJECTED_IMAGES

CLUSTER_COUNT = 4


def analyze(
    data: pd.DataFrame,
    output_dir: Path,
    accidents: pd.DataFrame | None = None,
    cluster_resamples: int = 50,
    spatial_permutations: int = 999,
    luminance: pd.DataFrame | None = None,
    rejected: pd.DataFrame | None = None,
):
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

    profiles = hourly_profiles(frame)
    cluster_count = min(CLUSTER_COUNT, len(profiles))
    if len(profiles) >= 2:
        try:
            labels = fit_clusters(profiles, cluster_count)
        except ImportError as exc:
            raise RuntimeError("scikit-learn is required for camera clustering; install requirements.") from exc
        clusters = pd.DataFrame({"camera_id": profiles.index, "cluster": labels})
    else:
        clusters = pd.DataFrame({"camera_id": profiles.index, "cluster": [0]})
    validation, camera_quality = cluster_validation(
        frame, profiles, cluster_count, resamples=cluster_resamples
    )
    if not camera_quality.empty:
        clusters = clusters.merge(camera_quality, on="camera_id", how="left", validate="one_to_one")
    clusters.to_csv(output_dir / "camera_clusters.csv", index=False)
    validation.to_csv(output_dir / "cluster_validation.csv", index=False)
    cluster_summary = cluster_profiles(frame, clusters)
    cluster_summary.to_csv(output_dir / "cluster_profiles.csv", index=False)

    # Second clustering on daily shape only (each camera divided by its own level).
    shape_validation, shape_quality = cluster_validation(
        frame, profiles, None, resamples=cluster_resamples, transform=shape_profiles, standardize=False
    )
    if shape_validation.empty:
        shape_clusters = pd.DataFrame(columns=["camera_id", "cluster"])
    else:
        shape_k = int(shape_validation.loc[shape_validation["chosen"], "k"].iloc[0])
        shape_clusters = pd.DataFrame(
            {
                "camera_id": profiles.index,
                "cluster": fit_clusters(profiles, shape_k, transform=shape_profiles, standardize=False),
            }
        ).merge(shape_quality, on="camera_id", how="left", validate="one_to_one")
    shape_summary = cluster_profiles(frame, shape_clusters)
    brightness = pd.DataFrame()
    if luminance is not None and not luminance.empty:
        brightness = brightness_check(luminance, frame)
        shape_summary = _add_cluster_luminance(shape_summary, shape_clusters, luminance, frame)
    shape_clusters.rename(columns={"cluster": "shape_cluster"}).to_csv(
        output_dir / "camera_shape_clusters.csv", index=False
    )
    shape_validation.to_csv(output_dir / "shape_cluster_validation.csv", index=False)
    shape_summary.to_csv(output_dir / "shape_cluster_profiles.csv", index=False)
    brightness.to_csv(output_dir / "brightness_check.csv", index=False)

    effects, lodo, count_model_note = count_regression(frame)
    effects.to_csv(output_dir / "count_model_effects.csv", index=False)
    lodo.to_csv(output_dir / "count_model_leave_one_date_out.csv", index=False)

    camera_table = camera_level_table(frame)
    spatial = spatial_autocorrelation(camera_table, permutations=spatial_permutations)
    hotspots = local_hotspots(camera_table, permutations=spatial_permutations)
    spatial.to_csv(output_dir / "spatial_autocorrelation.csv", index=False)
    hotspots.to_csv(output_dir / "spatial_hotspots.csv", index=False)

    peak = (
        frame.groupby(["camera_id", "hour"], as_index=False)["vehicle_count"]
        .mean()
        .sort_values(["camera_id", "vehicle_count"], ascending=[True, False])
        .groupby("camera_id", as_index=False)
        .first()
        .rename(columns={"hour": "peak_hour", "vehicle_count": "mean_vehicle_count"})
    )
    peak.to_csv(output_dir / "camera_peak_hours.csv", index=False)

    weekend_periods = weekend_by_period(frame)
    mix_by_hour = vehicle_mix_by_hour(frame)
    evening_mix = evening_vehicle_mix(frame)
    rankings = camera_rankings(frame)
    stability = rank_stability(frame)
    weekend_periods.to_csv(output_dir / "weekend_by_period.csv", index=False)
    mix_by_hour.to_csv(output_dir / "vehicle_mix_by_hour.csv", index=False)
    evening_mix.to_csv(output_dir / "evening_vehicle_mix.csv", index=False)
    rankings.to_csv(output_dir / "camera_rankings.csv", index=False)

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
        "cluster_validation": validation,
        "cluster_profiles": cluster_summary,
        "camera_shape_clusters": shape_clusters,
        "shape_cluster_validation": shape_validation,
        "shape_cluster_profiles": shape_summary,
        "brightness_check": brightness,
        "weekend_by_period": weekend_periods,
        "vehicle_mix_by_hour": mix_by_hour,
        "evening_vehicle_mix": evening_mix,
        "camera_rankings": rankings,
        "count_model_effects": effects,
        "count_model_leave_one_date_out": lodo,
        "spatial_autocorrelation": spatial,
        "spatial_hotspots": hotspots,
    }
    notes = {"count_model": count_model_note, "rank_stability": stability, "rejected": rejected}
    if accidents is not None and not accidents.empty:
        comparison = accident_traffic_comparison(frame, accidents)
        correlations = accident_traffic_correlations(comparison)
        comparison.to_csv(output_dir / "bma_accident_traffic_comparison.csv", index=False)
        correlations.to_csv(output_dir / "bma_accident_traffic_correlations.csv", index=False)
        outputs["bma_accident_traffic_comparison"] = comparison
        outputs["bma_accident_traffic_correlations"] = correlations
    findings_path = output_dir / "key_findings.md"
    write_key_findings(frame, outputs, findings_path, notes)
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
        unstacked = cell_means.unstack("condition")
        if not {reference, comparison}.issubset(unstacked.columns):
            continue  # one condition never occurs (e.g. data without weekend days)
        paired = unstacked.dropna(subset=[reference, comparison])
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


def write_key_findings(
    frame: pd.DataFrame, outputs: dict, output_path: Path, notes: dict | None = None
) -> None:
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
    lines.extend(_insight_findings(outputs, notes or {}))
    lines.extend(_count_model_findings(outputs["count_model_effects"], (notes or {}).get("count_model")))
    lines.extend(_cluster_findings(outputs["cluster_validation"], outputs["cluster_profiles"]))
    lines.extend(_shape_findings(
        outputs["shape_cluster_validation"], outputs["shape_cluster_profiles"], outputs["brightness_check"]
    ))
    lines.extend(_spatial_findings(outputs["spatial_autocorrelation"], outputs["spatial_hotspots"]))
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


def _insight_findings(outputs: dict, notes: dict) -> list[str]:
    lines = ["", "## New insights", ""]
    periods = outputs.get("weekend_by_period")
    if periods is not None and not periods.empty:
        by = periods.set_index("period")
        parts = [
            f"{name.replace('_', ' ')} ({row['hours']}) {row['pct_change']:+.1f}% "
            f"[{row['ci95_low']:+.1f} to {row['ci95_high']:+.1f}]"
            for name, row in by.iterrows()
            if name in ("morning", "midday", "evening")
        ]
        lines.append(
            "- **The weekend drop is a commuting effect.** Weekend vs. workday detections, matched within "
            "camera and hour (camera-bootstrap 95% CI): " + "; ".join(parts) + ". Midday traffic is about "
            "the same on both day types, so the overall weekend gap comes from the rush hours."
        )
    stability = notes.get("rank_stability") or {}
    rankings = outputs.get("camera_rankings")
    if stability.get("date_pairs") and rankings is not None and not rankings.empty:
        top = rankings.head(3)
        names = "; ".join(
            f"camera {row.camera_id}"
            + (f" ({row.location})" if "location" in rankings and isinstance(row.location, str) else "")
            + f", {row.mean_vehicle_count:.1f} per frame"
            + (f", {row.busy_share_pct:.0f}% of frames moderate or high" if "busy_share_pct" in rankings else "")
            for row in top.itertuples(index=False)
        )
        lines.append(
            f"- **Busy cameras stay busy.** Camera rankings by mean detections correlate at Spearman "
            f"{stability['mean_spearman']:.2f} on average between any two dates (lowest "
            f"{stability['min_spearman']:.2f}, {stability['date_pairs']} date pairs): location explains far "
            f"more than the day does. Busiest: {names}."
        )
    evening = outputs.get("evening_vehicle_mix")
    if evening is not None and not evening.empty:
        by = evening.set_index("vehicle_class")
        parts = []
        for name in ("truck", "motorcycle", "car"):
            if name not in by.index:
                continue
            row = by.loc[name]
            lower, total = int(row["cameras_lower_in_evening"]), int(row["cameras"])
            direction, count = ("lower", lower) if row["change_pp"] < 0 else ("higher", total - lower)
            parts.append(
                f"{name}s {row['day_share_pct']:.1f}% to {row['evening_share_pct']:.1f}% "
                f"({direction} at {count} of {total} cameras)"
            )
        lines.append(
            "- **The detected mix changes after dark.** Share of detections before 19:00 vs. 19:00-20:59: "
            + "; ".join(parts) + ". Small, unlit motorcycles are harder to detect at night, so part of "
            "this shift is likely a detection effect rather than a change in who is on the road."
        )
    rejected = notes.get("rejected")
    if rejected is not None and not rejected.empty and "reason" in rejected:
        lines.extend(["", "## Data quality", ""])
        reasons = ", ".join(f"{count:,} {reason}" for reason, count in rejected["reason"].value_counts().items())
        text = f"- The clean stage rejected {len(rejected):,} frames ({reasons})."
        white = rejected["reason"].eq("white")
        clock = pd.to_datetime(rejected.loc[white, "timestamp"], errors="coerce").dropna().dt.strftime("%H:%M")
        if not clock.empty:
            text += (
                f" All-white frames fall between {clock.min()} and {clock.max()}, in "
                f"one short capture round per day across up to {rejected.loc[white, 'camera_id'].nunique()} "
                "cameras: a collection problem, not faulty cameras. YOLO counted nothing on them, so they "
                "would have made the morning look quieter than it was."
            )
        lines.append(text)
    return lines


def _count_model_findings(effects: pd.DataFrame, note: str | None) -> list[str]:
    lines = ["", "## Count regression (exploratory)", ""]
    if effects.empty:
        lines.append(f"- Negative binomial model not fitted: {note or 'insufficient data'}.")
        return lines
    primary = effects.loc[effects["model"] == effects["model"].iloc[0]]
    first = primary.iloc[0]
    lines.append(
        f"- Negative binomial model of detections per camera/date/hour cell "
        f"({int(first['cells']):,} cells, {int(first['cameras'])} cameras, {int(first['dates'])} dates), "
        "with images per cell as exposure and camera and hour fixed effects. Overdispersion: Pearson "
        f"dispersion {first['poisson_pearson_dispersion']:.2f} under Poisson vs. "
        f"{first['pearson_dispersion']:.2f} under the negative binomial."
    )
    for row in effects.itertuples(index=False):
        if row.model != first["model"] and row.term != "rain":
            continue  # alternative specs only change the rain definition
        lines.append(
            f"- {row.description} ({row.model}): rate ratio **{row.rate_ratio:.3f}** "
            f"({row.pct_change:+.1f}%; camera-clustered 95% CI {row.ci95_low:.3f} to {row.ci95_high:.3f}); "
            f"leaving out one date at a time gives {row.lodo_rate_ratio_min:.3f} to {row.lodo_rate_ratio_max:.3f}."
        )
    lines.append(
        "- The interval reflects camera-to-camera noise only. With "
        f"{int(first['dates'])} dates, the weekend term rests on very few weekend days and rain is "
        "entangled with which days happened to be wet; treat these as exploratory until several more "
        "weeks are collected."
    )
    return lines


def _cluster_findings(validation: pd.DataFrame, profiles: pd.DataFrame) -> list[str]:
    lines = ["", "## Camera clusters", ""]
    if validation.empty or validation["silhouette"].isna().all():
        lines.append("- Too few cameras to validate the clusters.")
        return lines
    chosen = validation.loc[validation["chosen"]]
    best = validation.loc[validation["silhouette"].idxmax()]
    if not chosen.empty:
        row = chosen.iloc[0]
        lines.append(
            f"- K-means with k={int(row['k'])}: silhouette {row['silhouette']:.2f}; adjusted Rand index vs. "
            f"the full-data grouping is {row['date_bootstrap_ari_mean']:.2f} when dates are resampled "
            f"(5th percentile {row['date_bootstrap_ari_p05']:.2f}) and {row['camera_subsample_ari_mean']:.2f} "
            f"when 80% of cameras are reclustered ({_stability_label(row['date_bootstrap_ari_mean'])})."
        )
    lines.append(
        f"- Across k=2-{int(validation['k'].max())}, the highest silhouette is "
        f"{best['silhouette']:.2f} at k={int(best['k'])}. On the usual scale (>0.70 strong, 0.51-0.70 "
        "reasonable, 0.26-0.50 weak, <=0.25 none), the chosen grouping has "
        f"{_silhouette_strength(chosen.iloc[0]['silhouette'] if not chosen.empty else best['silhouette'])} "
        "structure: the clusters summarise a continuum of camera profiles rather than sharply distinct types."
    )
    for row in profiles.itertuples(index=False):
        lines.append(
            f"- Cluster {row.cluster}: {row.cameras} cameras, {row.mean_vehicle_count:.1f} vehicles per image, "
            f"overall peak {_hour(row.peak_hour)} (morning peak {_hour(row.am_peak_hour)}, "
            f"evening peak {_hour(row.pm_peak_hour)}), weekend/workday ratio {row.weekend_to_workday_ratio:.2f}."
        )
    return lines


def _add_cluster_luminance(summary, clusters, luminance, frame):
    """Attach each cluster's mean daytime/evening image luminance to its profile."""
    brightness = camera_brightness(luminance, frame)
    means = (
        clusters[["camera_id", "cluster"]]
        .merge(brightness, on="camera_id", how="inner")
        .groupby("cluster")[["day_luminance", "evening_luminance"]]
        .mean()
        .reset_index()
    )
    return summary.merge(means, on="cluster", how="left")


def _shape_findings(validation: pd.DataFrame, profiles: pd.DataFrame, brightness: pd.DataFrame) -> list[str]:
    lines = ["", "## Daily-shape clusters", ""]
    if validation.empty or validation["silhouette"].isna().all():
        lines.append("- Too few cameras to cluster daily shapes.")
        return lines
    row = validation.loc[validation["chosen"]].iloc[0]
    lines.append(
        "- Clustering each camera's 06:00-20:59 profile divided by its own mean groups cameras by timing, "
        f"not volume. The best silhouette is at k={int(row['k'])} ({row['silhouette']:.2f}, "
        f"{_silhouette_strength(row['silhouette'])} structure); adjusted Rand index "
        f"{row['date_bootstrap_ari_mean']:.2f} under date resampling and {row['camera_subsample_ari_mean']:.2f} "
        f"under camera subsampling ({_stability_label(row['date_bootstrap_ari_mean'])})."
    )
    for item in profiles.itertuples(index=False):
        text = (
            f"- Shape cluster {item.cluster}: {item.cameras} cameras, peak {_hour(item.peak_hour)} "
            f"(morning {_hour(item.am_peak_hour)}, evening {_hour(item.pm_peak_hour)}); 19-20h detections are "
            f"{item.evening_to_afternoon_ratio:.2f}x the 15-17h level; {item.mean_vehicle_count:.1f} vehicles per image"
        )
        if hasattr(item, "evening_luminance") and pd.notna(item.evening_luminance):
            text += f"; evening image luminance {item.evening_luminance:.0f}/255"
        lines.append(text + ".")
    if brightness.empty:
        lines.append(
            "- Evening drops may partly reflect missed detections in dark images. Run `make luminance` "
            "(needs the raw images) to test this."
        )
        return lines
    checks = brightness.set_index("check")
    across = checks.loc["evening_luminance"]
    within = checks.loc["within_camera_evening"]
    lines.append(
        f"- Darkness check: across cameras, evening image luminance vs. the evening detection drop has "
        f"Spearman r={across['spearman_r']:.2f} (p={across['p_value']:.2f}, {int(across['n'])} cameras). Within "
        f"the same camera and evening hour, brighter dates have slightly more detections (r={within['spearman_r']:.2f}, "
        f"{int(within['n']):,} sampled images). Darkness has a small effect on detection, but it does not explain "
        "which cameras drop most in the evening." if abs(across["spearman_r"]) < 0.3 else
        f"- Darkness check: across cameras, evening image luminance vs. the evening detection drop has "
        f"Spearman r={across['spearman_r']:.2f} (p={across['p_value']:.2f}); evening differences between "
        "cameras may partly be detection artefacts in dark images."
    )
    return lines


def _stability_label(ari: float) -> str:
    if pd.isna(ari):
        return "stability not assessed"
    if ari >= 0.8:
        return "stable"
    if ari >= 0.6:
        return "moderately stable"
    return "unstable: the overall shapes are informative, but individual camera memberships are not reliable"


def _silhouette_strength(value: float) -> str:
    if value > 0.70:
        return "strong"
    if value > 0.50:
        return "reasonable"
    if value > 0.25:
        return "weak"
    return "no substantial"


def _hour(value) -> str:
    return f"{int(value):02d}:00" if pd.notna(value) else "n/a"


def _spatial_findings(spatial: pd.DataFrame, hotspots: pd.DataFrame) -> list[str]:
    lines = ["", "## Spatial patterns", ""]
    if spatial.empty:
        lines.append("- Camera locations unavailable or too few cameras for spatial tests.")
        return lines
    for row in spatial.itertuples(index=False):
        lines.append(
            f"- {row.variable}: Moran's I {row.morans_i:.2f} (chance expectation {row.expected_i:.2f}; "
            f"permutation p={row.p_value:.3f}, {row.neighbors} nearest neighbours)."
        )
    traffy = next((c for c in spatial["variable"] if c.startswith("traffy_total_")), None)
    if not hotspots.empty and "mean_vehicle_count_cluster" in hotspots:
        hot = hotspots["mean_vehicle_count_cluster"] == "HH"
        surviving = int((hotspots["mean_vehicle_count_q_value"] < 0.05).sum())
        text = f"- {int(hot.sum())} cameras sit in local high-traffic hotspots (local Moran's I, p<0.05"
        text += f"; {surviving} cameras of any type remain significant after FDR correction)"
        if traffy and f"{traffy}_cluster" in hotspots:
            both = int((hot & (hotspots[f"{traffy}_cluster"] == "HH")).sum())
            text += f"; {both} of them are also in a {traffy} complaint hotspot"
        lines.append(text + ".")
    lines.append(
        "- Traffy features count complaints within a fixed radius, so nearby cameras share complaints and "
        "are spatially correlated by construction. BMA accident data is district/time aggregated and "
        "cannot locate crash hotspots."
    )
    return lines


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
    parser.add_argument(
        "--luminance", type=Path, default=None,
        help="Luminance samples from `make luminance` (default: used with the full analytics table only)",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        sys.exit(f"Analytics table not found: {args.input}. Run `make merge` first.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    accidents = pd.read_csv(BMA_ACCIDENTS_BY_TIME) if BMA_ACCIDENTS_BY_TIME.is_file() else None
    if accidents is None:
        print(f"INFO: BMA accident data not found, skipping: {BMA_ACCIDENTS_BY_TIME}")
    luminance_path = args.luminance or (IMAGE_LUMINANCE if args.input.resolve() == ANALYTICS.resolve() else None)
    luminance = None
    if luminance_path is not None and luminance_path.is_file():
        luminance = pd.read_csv(luminance_path)
    else:
        print("INFO: image luminance samples not found; run `make luminance` for the darkness check.")
    rejected = None
    if args.input.resolve() == ANALYTICS.resolve() and REJECTED_IMAGES.is_file():
        rejected = pd.read_csv(REJECTED_IMAGES)
    outputs = analyze(
        pd.read_csv(args.input), args.output_dir, accidents=accidents, luminance=luminance, rejected=rejected
    )
    print(f"wrote analysis tables: {', '.join(outputs)}")


if __name__ == "__main__":
    main()
