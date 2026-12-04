"""Interactive Streamlit dashboard for Bangkok CCTV traffic analytics."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ANALYTICS

st.set_page_config(page_title="Bangkok CCTV Traffic", layout="wide")
st.title("Bangkok CCTV Traffic Patterns")
st.caption("Counts are detected vehicles per image, not calibrated vehicles per lane or road density.")

data_path = Path(__import__("os").environ.get("TRAFFIC_ANALYTICS", str(ANALYTICS)))
if not data_path.is_file():
    st.error(f"Analytics data not found: {data_path}. Run `make all` first.")
    st.stop()

data = pd.read_csv(data_path, parse_dates=["timestamp"])
if data.empty:
    st.warning("The analytics table is empty.")
    st.stop()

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
    st.subheader("Average by hour")
    st.bar_chart(filtered.groupby("hour")["vehicle_count"].mean())
with right:
    st.subheader("Workday / weekend / holiday")
    if "is_holiday" in filtered:
        filtered["day_type"] = "workday"
        filtered.loc[filtered["timestamp"].dt.dayofweek >= 5, "day_type"] = "weekend"
        filtered.loc[filtered["is_holiday"].fillna(False), "day_type"] = "holiday"
        st.bar_chart(filtered.groupby("day_type")["vehicle_count"].mean())
    else:
        st.info("Holiday flags are unavailable; run `make holidays` and `make merge`.")

if "precipitation_mm" in filtered and filtered["precipitation_mm"].notna().any():
    st.subheader("Rain vs. no-rain")
    rain_data = filtered.dropna(subset=["precipitation_mm"]).copy()
    rain_data["rain_status"] = rain_data["precipitation_mm"].gt(0).map(
        {True: "Rain", False: "No rain"}
    )
    st.bar_chart(rain_data.groupby("rain_status")["vehicle_count"].mean())

for pollutant in ("pm2_5_ug_m3", "pm10_ug_m3"):
    if pollutant in filtered and filtered[pollutant].notna().any():
        st.subheader(f"Traffic vs. {pollutant.replace('_ug_m3', '').upper()}")
        st.scatter_chart(
            filtered.dropna(subset=[pollutant]),
            x=pollutant,
            y="vehicle_count",
            color="camera_id",
        )

if {"latitude", "longitude"}.issubset(filtered.columns):
    locations = (
        filtered.dropna(subset=["latitude", "longitude"])
        .groupby(["camera_id", "latitude", "longitude"], as_index=False)["vehicle_count"]
        .mean()
        .rename(columns={"latitude": "lat", "longitude": "lon"})
    )
    if not locations.empty:
        st.subheader("Camera locations")
        st.map(locations, size="vehicle_count")

if "congestion_level" in filtered:
    st.subheader("Congestion level counts")
    st.bar_chart(filtered["congestion_level"].value_counts())
