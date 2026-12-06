"""Interactive dashboard for the Bangkok CCTV development or full dataset."""
import os
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from src.config import ANALYTICS, DEV_ANALYTICS

st.set_page_config(page_title="Bangkok CCTV Traffic", layout="wide")
st.title("Bangkok CCTV Traffic Patterns")
st.caption(
    "Vehicle detections per image are not calibrated road density. "
    "Traffic/weather comparisons are observational, not causal."
)

default_data = ANALYTICS if ANALYTICS.is_file() else DEV_ANALYTICS
configured_data = os.environ.get("TRAFFIC_ANALYTICS", "").strip()
data_path = Path(configured_data) if configured_data else default_data
if not data_path.is_file():
    st.error(f"Analytics data not found: {data_path}. Run the pipeline first.")
    st.stop()

data = pd.read_csv(data_path, parse_dates=["timestamp"])
if data.empty:
    st.warning("The analytics table is empty.")
    st.stop()

analysis_dir = (
    data_path.parent / "dev"
    if data_path.name == DEV_ANALYTICS.name
    else data_path.parent
)
cluster_path = analysis_dir / "camera_clusters.csv"
clusters = pd.read_csv(cluster_path) if cluster_path.is_file() else None

st.caption(f"Dataset: `{data_path.name}` | Images: {len(data):,}")
findings_path = analysis_dir / "key_findings.md"
if findings_path.is_file():
    with st.expander("Key findings and interpretation", expanded=False):
        st.markdown(findings_path.read_text(encoding="utf-8"))
cameras = sorted(data["camera_id"].dropna().astype(str).unique())
selected_cameras = st.sidebar.multiselect("Camera", cameras, default=cameras)
filtered = data[data["camera_id"].astype(str).isin(selected_cameras)].copy()
if filtered.empty:
    st.info("Select at least one camera.")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Images", f"{len(filtered):,}")
col2.metric("Mean vehicles / image", f"{filtered['vehicle_count'].mean():.1f}")
col3.metric("Cameras", f"{filtered['camera_id'].nunique():,}")

st.subheader("Traffic over time")
timeseries = (
    filtered.set_index("timestamp")
    .groupby(pd.Grouper(freq="h"))["vehicle_count"]
    .mean()
    .dropna()
)
st.line_chart(timeseries)

left, right = st.columns(2)
with left:
    st.subheader("Average vehicles by hour")
    st.bar_chart(filtered.groupby("hour")["vehicle_count"].mean())
with right:
    st.subheader("Peak hour by camera")
    camera_hours = (
        filtered.groupby(["camera_id", "hour"], as_index=False)["vehicle_count"]
        .mean()
        .sort_values(["camera_id", "vehicle_count"], ascending=[True, False])
        .drop_duplicates("camera_id")
        .rename(columns={"hour": "peak_hour", "vehicle_count": "mean_vehicles"})
        .sort_values("camera_id")
    )
    st.dataframe(camera_hours, hide_index=True, width="stretch")

st.subheader("Workday, weekend, and public holiday")
filtered["day_type"] = "workday"
filtered.loc[filtered["timestamp"].dt.dayofweek >= 5, "day_type"] = "weekend"
if "is_holiday" in filtered:
    filtered.loc[filtered["is_holiday"].fillna(False), "day_type"] = "holiday"
day_type_means = (
    filtered.groupby("day_type")["vehicle_count"]
    .mean()
    .reindex(["workday", "weekend", "holiday"])
    .dropna()
)
st.bar_chart(day_type_means)
if "is_holiday" not in filtered or not filtered["is_holiday"].fillna(False).any():
    st.info("No selected images fall on a public holiday; holiday traffic cannot be compared in this sample.")

rain_data = filtered.dropna(subset=["precipitation_mm"]).copy()
if not rain_data.empty:
    rain_data["rain_status"] = rain_data["precipitation_mm"].gt(0).map(
        {True: "Rain", False: "No rain"}
    )
    rain_summary = (
        rain_data.groupby("rain_status")["vehicle_count"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "mean_vehicles", "count": "image_count"})
    )
    st.subheader("Rain vs. no rain")
    st.bar_chart(rain_summary["mean_vehicles"])
    st.dataframe(rain_summary, width="stretch")
    if {"Rain", "No rain"}.issubset(rain_summary.index):
        baseline = rain_summary.loc["No rain", "mean_vehicles"]
        if baseline:
            change = (rain_summary.loc["Rain", "mean_vehicles"] / baseline - 1) * 100
            st.metric("Difference in rainy images", f"{change:+.1f}%")

for pollutant in ("pm2_5_ug_m3", "pm10_ug_m3"):
    if pollutant in filtered and filtered[pollutant].notna().any():
        st.subheader(f"Traffic vs. {pollutant.replace('_ug_m3', '').upper()}")
        st.scatter_chart(
            filtered.dropna(subset=[pollutant]),
            x=pollutant,
            y="vehicle_count",
            color="camera_id",
        )

if clusters is not None and not clusters.empty:
    cluster_data = filtered.merge(clusters, on="camera_id", how="left", validate="many_to_one")
    if cluster_data["cluster"].notna().any():
        st.subheader("Camera clusters by hourly traffic pattern")
        cluster_profile = (
            cluster_data.groupby(["hour", "cluster"])["vehicle_count"]
            .mean()
            .unstack("cluster")
            .sort_index()
        )
        st.line_chart(cluster_profile)
        st.caption("Cluster IDs are pattern groups, not rankings of traffic severity.")
        st.bar_chart(cluster_data.groupby("cluster")["camera_id"].nunique())

if {"latitude", "longitude"}.issubset(filtered.columns):
    locations = (
        filtered.dropna(subset=["latitude", "longitude"])
        .groupby(["camera_id", "latitude", "longitude"], as_index=False)["vehicle_count"]
        .mean()
        .rename(columns={"latitude": "lat", "longitude": "lon"})
    )
    if clusters is not None:
        locations = locations.merge(
            clusters, on="camera_id", how="left", validate="one_to_one"
        )
    if not locations.empty:
        st.subheader("Spatial comparison: mean vehicles detected per camera")
        center = pdk.ViewState(
            latitude=locations["lat"].mean(),
            longitude=locations["lon"].mean(),
            zoom=10,
        )
        heatmap = pdk.Layer(
            "HeatmapLayer",
            data=locations,
            get_position="[lon, lat]",
            get_weight="vehicle_count",
            radius_pixels=60,
        )
        st.pydeck_chart(pdk.Deck(layers=[heatmap], initial_view_state=center))

traffy_total = next(
    (c for c in filtered.columns if c.startswith("traffy_total_") and c.endswith("m")), None
)
if traffy_total is not None and filtered[traffy_total].notna().any():
    radius = traffy_total.removeprefix("traffy_total_")
    st.subheader(f"Citizen complaints within {radius} of each camera (Traffy Fondue)")
    st.caption(
        "Complaint counts reflect reporting behaviour as well as conditions on the road. "
        "Categories come from keywords in the complaint text."
    )
    complaint_columns = [
        c for c in filtered.columns
        if c.startswith("traffy_") and c.endswith(f"_{radius}") and c != traffy_total
    ]
    per_camera = filtered.groupby("camera_id").agg(
        mean_vehicles=("vehicle_count", "mean"),
        **{c: (c, "first") for c in [traffy_total, *complaint_columns]},
    ).reset_index()
    left, right = st.columns(2)
    with left:
        st.scatter_chart(per_camera, x=traffy_total, y="mean_vehicles")
        st.caption("Each point is a camera: nearby complaints vs. mean vehicles detected.")
    with right:
        by_category = (
            per_camera[complaint_columns]
            .sum()
            .rename(lambda c: c.removeprefix("traffy_").removesuffix(f"_{radius}"))
            .sort_values(ascending=False)
        )
        st.bar_chart(by_category)
        st.caption("Complaints near the selected cameras, by category.")
    correlation_path = analysis_dir / "traffy_correlations.csv"
    if correlation_path.is_file():
        correlations = pd.read_csv(correlation_path)
        if not correlations.empty:
            st.dataframe(correlations.round(3), hide_index=True, width="stretch")
            st.caption("Spearman correlation across cameras; association only, not causation.")

accident_comparison_path = analysis_dir / "bma_accident_traffic_comparison.csv"
accident_correlation_path = analysis_dir / "bma_accident_traffic_correlations.csv"
if accident_comparison_path.is_file():
    accident_comparison = pd.read_csv(accident_comparison_path)
    if not accident_comparison.empty:
        st.subheader("BMA accident counts vs. CCTV vehicle detections")
        st.caption(
            "Each point is a date and 3-hour time bin. Accident counts are citywide; "
            "vehicle counts are the average of camera-level means across the full camera network. "
            "This is a descriptive association, not a local or causal comparison."
        )
        st.scatter_chart(
            accident_comparison,
            x="mean_vehicle_count",
            y="total_accidents",
            color="time_period",
        )
        if accident_correlation_path.is_file():
            accident_correlations = pd.read_csv(accident_correlation_path)
            st.dataframe(accident_correlations.round(3), hide_index=True, width="stretch")

def read_table(name):
    path = analysis_dir / name
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


effects = read_table("count_model_effects.csv")
validation = read_table("cluster_validation.csv")
cluster_summary = read_table("cluster_profiles.csv")
spatial = read_table("spatial_autocorrelation.csv")
hotspots = read_table("spatial_hotspots.csv")
if not (effects.empty and validation.empty and spatial.empty):
    st.header("Statistical models (exploratory)")
    st.caption(
        "Fitted on all cameras; the camera filter does not apply. With only a few collection dates, "
        "day-level effects rest on very few independent days."
    )
if not effects.empty:
    st.subheader("Negative binomial count model")
    st.caption(
        "Rate ratio < 1 means fewer detections per image, holding camera and hour fixed. "
        "LODO = range when each date is left out in turn."
    )
    st.dataframe(
        effects[[
            "model", "description", "rate_ratio", "ci95_low", "ci95_high", "p_value",
            "lodo_rate_ratio_min", "lodo_rate_ratio_max", "cells", "dates",
        ]].round(3),
        hide_index=True,
        width="stretch",
    )
if not validation.empty:
    st.subheader("Cluster validation")
    left, right = st.columns(2)
    with left:
        st.line_chart(validation.set_index("k")[["silhouette", "date_bootstrap_ari_mean", "camera_subsample_ari_mean"]])
        st.caption("Silhouette: separation (0.26-0.50 weak). ARI: agreement with the full-data grouping when resampled.")
    with right:
        if not cluster_summary.empty:
            st.dataframe(
                cluster_summary.drop(columns=["example_locations"]).round(2), hide_index=True, width="stretch"
            )
shape_clusters = read_table("camera_shape_clusters.csv")
shape_validation = read_table("shape_cluster_validation.csv")
shape_summary = read_table("shape_cluster_profiles.csv")
brightness = read_table("brightness_check.csv")
if not shape_clusters.empty:
    st.subheader("Daily-shape clusters (traffic level removed)")
    shape_data = data.loc[data["hour"].between(6, 20)].merge(
        shape_clusters[["camera_id", "shape_cluster"]], on="camera_id", how="inner"
    )
    camera_hour = shape_data.groupby(["shape_cluster", "camera_id", "hour"])["vehicle_count"].mean()
    relative = camera_hour / camera_hour.groupby(level=["shape_cluster", "camera_id"]).transform("mean")
    st.line_chart(relative.groupby(level=["hour", "shape_cluster"]).mean().unstack("shape_cluster"))
    chosen_shape = shape_validation.loc[shape_validation["chosen"]] if not shape_validation.empty else shape_validation
    caption = "Each line is the average of cameras' profiles divided by their own mean (1.0 = that camera's average)."
    if not chosen_shape.empty:
        caption += (
            f" Date-resampling agreement (ARI) {chosen_shape['date_bootstrap_ari_mean'].iloc[0]:.2f}: "
            "below 0.6 means individual camera memberships are not reliable."
        )
    st.caption(caption)
    if not shape_summary.empty:
        st.dataframe(shape_summary.drop(columns=["example_locations"]).round(2), hide_index=True, width="stretch")
if not brightness.empty:
    st.subheader("Darkness check: image luminance vs. detections")
    st.dataframe(brightness.round(3), hide_index=True, width="stretch")
    st.caption("Sampled one image per camera/date/hour (`make luminance`). Tests whether evening drops are a detection artefact.")
if not spatial.empty:
    st.subheader("Spatial autocorrelation")
    st.dataframe(spatial.round(3), hide_index=True, width="stretch")
    cluster_column = "mean_vehicle_count_cluster"
    if not hotspots.empty and cluster_column in hotspots:
        colors = {
            "HH": [215, 48, 39, 220], "LL": [69, 117, 180, 220],
            "HL": [253, 174, 97, 220], "LH": [171, 217, 233, 220],
        }
        points = hotspots.assign(
            color=hotspots[cluster_column].map(colors).apply(
                lambda c: c if isinstance(c, list) else [150, 150, 150, 120]
            )
        )
        layer = pdk.Layer(
            "ScatterplotLayer", data=points, get_position="[longitude, latitude]",
            get_fill_color="color", get_radius=350, pickable=True,
        )
        view = pdk.ViewState(latitude=points["latitude"].mean(), longitude=points["longitude"].mean(), zoom=10.5)
        st.pydeck_chart(pdk.Deck(
            layers=[layer], initial_view_state=view,
            tooltip={"text": "Camera {camera_id}\n{" + cluster_column + "}"},
        ))
        st.caption(
            "Local Moran's I for mean vehicles per image: red = high-traffic hotspot (HH), blue = cold spot (LL), "
            "orange/light blue = outliers, grey = not significant at p<0.05 (uncorrected; see q-values)."
        )

if "congestion_level" in filtered:
    st.subheader("Detected congestion labels")
    st.bar_chart(filtered["congestion_level"].value_counts())
