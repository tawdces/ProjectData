# Bangkok CCTV Traffic Patterns

Turn Bangkok traffic-camera images into per-image vehicle counts, enrich them with weather and calendar/location data, and explore temporal and spatial patterns.

## Pipeline

1. **Ingest** scans `data/raw/images/` and parses camera IDs and timestamps from filenames (or EXIF `DateTimeOriginal`).
2. **Clean** removes unreadable, near-black, and byte-identical repeated images per camera. Rejections are written to `data/interim/rejected_images.csv`.
3. **Detect** runs pretrained Ultralytics YOLO on COCO classes: car, motorcycle, bus, and truck.
4. **Enrich** optionally joins hourly Open-Meteo historical weather and PM2.5/PM10, Thai public holidays, and camera metadata.
5. **Analyze** exports hourly patterns, workday/weekend/holiday comparisons, rain comparisons, per-camera air-quality correlations, peak hours, and camera clusters.
6. **Dashboard** presents interactive time, weather, and location views in Streamlit.

## Setup

Install Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

Place images in `data/raw/images/<camera_id>/` (recommended) or use filenames such as `CAM_12_2026-08-25_06-10-00.jpg`. Filename timestamps are interpreted as Bangkok local time. If files are stored directly in the image directory, the filename must include a camera identifier outside its timestamp.

## Run

From the project root:

```powershell
make check
make all
```

The first detection run downloads the default `yolov8n.pt` model. Set another model or confidence threshold with:

```powershell
python -m src.detect.detect --model yolov8n.pt --confidence 0.25
```

### Optional enrichment

Provide camera metadata at `data/external/cctv_info.csv` with one row per camera and at least `camera_id`, `latitude`, and `longitude`. The existing BMA-style columns such as `location`, `location_detail`, and their English equivalents are retained as metadata. Do not include `ip_address` in analysis exports; the merge stage drops that column. Then fetch archived weather for the date range represented in detections:

```powershell
python -m src.external.weather
```

Open-Meteo weather and air-quality archives are subject to availability and request limits. Run the fetch once coordinates are complete; the script reports cameras without coordinates and surfaces API errors instead of silently generating incomplete data. Air-quality correlations are exploratory and do not imply that pollution causes traffic changes.

The `make all` target generates Thai public holidays using the `holidays` package and merges the calendar. If camera metadata or weather is absent, merge reports the skipped input. For weather to appear in the merged data, run `make weather` before `make merge`.

### Dashboard

```powershell
make dashboard
```

The dashboard loads `data/processed/traffic_analytics.csv`; override it with the `TRAFFIC_ANALYTICS` environment variable.

## Outputs

- `data/interim/images_index.csv`, `clean_images_index.csv`, `rejected_images.csv`, `detections.csv`
- `data/external/holidays.csv`, optional `cameras.csv` and `weather.csv`
- `data/processed/traffic_analytics.csv`, `hourly_patterns.csv`, `day_type_comparison.csv`, `rain_comparison.csv`, `air_quality_correlations.csv`, `camera_clusters.csv`, `camera_peak_hours.csv`

All data artifacts are ignored by git. Congestion labels use a simple per-image vehicle-count threshold (low ≤10, moderate 11–25, high >25); calibrate these thresholds for camera view, road geometry, and detection performance before interpreting them as true road congestion. Counts are not normalized by lane count or visible road area.

Run focused tests with:

```powershell
python -m unittest discover -s tests
```
