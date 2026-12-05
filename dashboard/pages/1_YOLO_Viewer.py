"""See what YOLO detects in individual CCTV images, next to the pipeline's numbers."""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ANALYTICS, DEV_ANALYTICS, RAW_IMAGES, ROOT
from src.detect.detect import VEHICLE_CLASSES
from src.viewer import RAIN_THRESHOLD_MM, available_rows, filter_rows, summarize_boxes

st.set_page_config(page_title="YOLO Viewer", layout="wide")
st.title("YOLO Viewer")
st.caption(
    "Pick an image to see the vehicles YOLO finds in it, next to the counts the pipeline stored. "
    "Only images stored on this computer under data/raw/images can be shown."
)


@st.cache_data(show_spinner="Loading analytics table...")
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["timestamp"])


@st.cache_data(show_spinner="Finding images on this computer...")
def local_rows(path: str) -> pd.DataFrame:
    data = load_data(path)
    folders = {p.name for p in (RAW_IMAGES / "cctv_images").glob("*") if p.is_dir()}
    candidates = data[data["camera_id"].astype(str).isin(folders)]
    return available_rows(candidates, RAW_IMAGES)


@st.cache_resource(show_spinner="Loading YOLO model...")
def load_model(name: str):
    from ultralytics import YOLO

    weights = ROOT / name
    return YOLO(str(weights) if weights.is_file() else name)  # downloads on first use


@st.cache_data(show_spinner="Running YOLO...", max_entries=64)
def run_yolo(relative_path: str, model_name: str, confidence: float, image_size: int):
    result = load_model(model_name).predict(
        str(RAW_IMAGES / relative_path),
        classes=list(VEHICLE_CLASSES.values()),
        conf=confidence,
        imgsz=image_size,
        verbose=False,
    )[0]
    annotated = result.plot(line_width=2)[:, :, ::-1]  # BGR -> RGB
    boxes = result.boxes
    return annotated, boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()


default_data = ANALYTICS if ANALYTICS.is_file() else DEV_ANALYTICS
configured = os.environ.get("TRAFFIC_ANALYTICS", "").strip()
data_path = Path(configured) if configured else default_data
if not data_path.is_file():
    st.error(f"Analytics data not found: {data_path}. Run the pipeline first.")
    st.stop()

rows = local_rows(str(data_path))
if rows.empty:
    st.warning(
        "None of the images in the analytics table are on this computer. Copy camera folders to "
        "`data/raw/images/cctv_images/<camera_id>/` to use this page."
    )
    st.stop()

# ---- Filters ---------------------------------------------------------------
st.sidebar.header("Filter images")
period_label = st.sidebar.radio(
    "Time of day", ["All", "Day (06:00-17:59)", "Evening/night (18:00 onward)"]
)
period = {"All": "all", "Day (06:00-17:59)": "day", "Evening/night (18:00 onward)": "night"}[period_label]
rain_only = st.sidebar.checkbox(f"Only rain of at least {RAIN_THRESHOLD_MM} mm in that hour")
max_count = int(rows["vehicle_count"].max())
count_range = st.sidebar.slider("Vehicles counted by the pipeline", 0, max_count, (0, max_count))
filtered = filter_rows(rows, period=period, rain_only=rain_only, count_range=count_range)

st.sidebar.caption(
    f"{len(filtered):,} of {len(rows):,} local images match "
    f"({rows['camera_id'].nunique()} cameras on this computer)."
)
if filtered.empty:
    st.info("No local images match these filters.")
    st.stop()

camera_names = (
    filtered.drop_duplicates("camera_id").set_index("camera_id")["location_en"]
    if "location_en" in filtered
    else pd.Series(dtype=str)
)
cameras = sorted(filtered["camera_id"].unique())


def camera_label(camera_id) -> str:
    name = camera_names.get(camera_id)
    return f"{camera_id} - {name}" if isinstance(name, str) else str(camera_id)


def pick_random():
    choice = filtered.sample(1).iloc[0]
    st.session_state["viewer_camera"] = choice["camera_id"]
    st.session_state["viewer_path"] = choice["path"]


if st.session_state.get("viewer_camera") not in cameras:
    st.session_state.pop("viewer_camera", None)
st.sidebar.button("Random image", on_click=pick_random, width="stretch")
camera = st.sidebar.selectbox("Camera", cameras, format_func=camera_label, key="viewer_camera")

camera_rows = filtered[filtered["camera_id"] == camera].sort_values("timestamp")
labels = {
    row.path: f"{row.timestamp:%a %d %b %H:%M} - {row.vehicle_count} vehicles"
    for row in camera_rows.itertuples()
}
if st.session_state.get("viewer_path") not in labels:
    st.session_state.pop("viewer_path", None)
image_path = st.sidebar.selectbox(
    "Image", list(labels), format_func=labels.get, key="viewer_path"
)
row = camera_rows.set_index("path").loc[image_path]

# ---- Detection settings ----------------------------------------------------
MODELS = {
    "yolo11m.pt": "yolo11m (used for the analysis)",
    "yolov8n.pt": "yolov8n (first run, smaller)",
}
model_col, left, right = st.columns(3)
model_name = model_col.selectbox(
    "Model", list(MODELS), format_func=MODELS.get,
    help="The stored counts come from yolo11m. Switch to yolov8n to see what the smaller model missed.",
)
confidence = left.slider(
    "Confidence threshold", 0.05, 0.90, 0.25, 0.05,
    help="The pipeline used 0.25. Lower values keep less certain boxes.",
)
image_size = right.select_slider(
    "YOLO input size (pixels)", options=[640, 960, 1280], value=640,
    help="The pipeline used 640. Larger sizes can find smaller, distant vehicles but run slower.",
)

annotated, class_ids, confidences, xyxy = run_yolo(image_path, model_name, confidence, image_size)
boxes = summarize_boxes(class_ids, confidences, xyxy)

# ---- Images ------------------------------------------------------------------
st.subheader(f"Camera {camera_label(camera)}  |  {row['timestamp']:%A %d %B %Y, %H:%M:%S}")
original_col, yolo_col = st.columns(2)
original_col.image(str(RAW_IMAGES / image_path), caption="Original image", width="stretch")
yolo_col.image(annotated, caption=f"{model_name.removesuffix('.pt')} at confidence {confidence:.2f}, size {image_size}", width="stretch")

# ---- Numbers -----------------------------------------------------------------
pipeline_total = int(row["vehicle_count"])
m1, m2, m3, m4 = st.columns(4)
m1.metric("Pipeline count (CSV)", pipeline_total)
m2.metric("Boxes now", len(boxes), delta=len(boxes) - pipeline_total)
m3.metric("Congestion label", str(row.get("congestion_level", "-")))
m4.metric("Mean box confidence", f"{boxes['confidence'].mean():.2f}" if len(boxes) else "-")
st.caption(
    "With yolo11m at the pipeline's settings (0.25, 640), counts can differ by a vehicle or two, "
    "because the pipeline ran images in batches of 32."
)

counts_col, boxes_col, context_col = st.columns([1, 1.4, 1])
with counts_col:
    st.markdown("**Vehicles by type**")
    now_counts = boxes["vehicle"].value_counts()
    st.dataframe(
        pd.DataFrame(
            {
                "vehicle": list(VEHICLE_CLASSES),
                "pipeline (CSV)": [int(row[name]) for name in VEHICLE_CLASSES],
                "now": [int(now_counts.get(name, 0)) for name in VEHICLE_CLASSES],
            }
        ),
        hide_index=True,
        width="stretch",
    )
with boxes_col:
    st.markdown("**Detected boxes**")
    if boxes.empty:
        st.info("YOLO found no vehicles at these settings.")
    else:
        st.dataframe(
            boxes.sort_values("confidence", ascending=False),
            hide_index=True,
            width="stretch",
            height=min(400, 38 + 35 * len(boxes)),
        )
        st.caption("Small boxes (a few dozen pixels) are distant vehicles, which YOLO often misses.")
with context_col:
    st.markdown("**Context for this hour**")
    context = {
        "Location": row.get("location_en"),
        "Direction": row.get("location_detail_en"),
        "Rain (mm)": row.get("precipitation_mm"),
        "Temperature (C)": row.get("temperature_c"),
        "PM2.5 (ug/m3)": row.get("pm2_5_ug_m3"),
        "Traffy complaints within 500 m": row.get("traffy_total_500m"),
        "Weekend": row.get("is_weekend"),
    }
    st.dataframe(
        pd.DataFrame(
            [(k, "-" if pd.isna(v) else str(v)) for k, v in context.items()],
            columns=["field", "value"],
        ),
        hide_index=True,
        width="stretch",
    )
