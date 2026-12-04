# Bangkok CCTV Traffic Patterns

Python pipeline and Streamlit dashboard for exploring traffic patterns from Bangkok CCTV images.

## What the pipeline does

1. **Ingest** scans images and parses `camera_id` and Bangkok-local timestamps from filenames or EXIF.
2. **Clean** removes unreadable, near-black, and byte-identical duplicate images per camera. A progress bar reports scan progress.
3. **Detect** runs pretrained Ultralytics YOLO (default: `yolov8n.pt`) and counts COCO `car`, `motorcycle`, `bus`, and `truck` classes.
4. **Enrich** joins camera locations, hourly Open-Meteo weather and PM2.5/PM10, and Thai public holidays.
5. **Analyze** exports per-camera peak hours, workday/weekend/holiday and rain comparisons, air-quality correlations, and camera clusters.
6. **Dashboard** visualizes traffic over time, peaks, weather, clusters, and camera locations.

Vehicle counts are detections per image, not calibrated road density. Congestion labels use a simple per-image threshold (low ≤10, moderate 11–25, high >25); calibrate these for camera view, road geometry, and detection performance before interpreting them.

## Data and privacy

Keep raw images, camera CSVs, generated tables, and model weights local. They are excluded by `.gitignore`; do not commit CCTV images or `ip_address`. Camera metadata must be available locally at `data/external/cctv_info.csv` with `camera_id`, `latitude`, and `longitude`. Location columns from the source CSV are retained, while `ip_address` is dropped during merge.

The current image archive is organized as:

```text
data/raw/images/<archive>/<camera_id>/<image_filename>
```

For example:

```text
data/raw/images/cctv_images/1028/1028_<location>_20260825_061012.jpg
```

Filenames must contain a parseable timestamp (for example `20260825_061012`) or expose EXIF `DateTimeOriginal`. The source camera CSV provides locations, not per-image capture times.

## Setup

Use Python 3.10 or newer and install dependencies:

```powershell
python -m pip install -r requirements.txt
```

GNU Make is used by the commands below. The first YOLO run downloads the model weights automatically; `*.pt` files are ignored by git.

## Development dataset: 1,000-image test

Use this flow while developing. It samples up to 1,000 images evenly across cameras and timestamps, then runs **Clean → YOLO → Merge → Analyze**. It does not run full-dataset cleaning or inference, and writes to separate `dev_*` outputs:

```powershell
make dev-test
```

Outputs:

- `data/interim/dev_clean_images_index.csv`
- `data/interim/dev_rejected_images.csv`
- `data/interim/dev_detections.csv`
- `data/processed/dev_traffic_analytics.csv`
- `data/processed/dev/*.csv` (hourly patterns, day types, rain/AQ comparisons, camera peaks, and clusters)

The default dev target does not fetch external data. To enrich this sample, with coordinates present in `cctv_info.csv`, run:

```powershell
python -m src.external.weather --detections data/interim/dev_detections.csv --output data/external/dev_weather.csv
python -m src.external.holidays --detections data/interim/dev_detections.csv --output data/external/dev_holidays.csv
python -m src.merge.merge --detections data/interim/dev_detections.csv --weather data/external/dev_weather.csv --holidays data/external/dev_holidays.csv --output data/processed/dev_traffic_analytics.csv
python -m src.analysis.analyze --input data/processed/dev_traffic_analytics.csv --output-dir data/processed/dev
```

The development sample is useful for validating code and visualizations, not for drawing final conclusions. If the sampled dates do not include a public holiday, the holiday comparison will be unavailable.

## Full dataset

To run all images without external weather:

```powershell
make all
```

To include weather and air quality in the full analytics table, run stages in this order instead:

```powershell
make ingest
make clean
make detect
make weather
make holidays
make merge
make analyze
```

The weather fetch uses the coordinates in `cctv_info.csv` and the date range in detections. It calls Open-Meteo's historical weather and air-quality APIs; availability and request limits apply. The holiday stage generates a Thai calendar using the `holidays` package. Weather/AQ comparisons are observational and do not establish causation.

## Dashboard

```powershell
make dashboard
```

When dev analytics exist, the dashboard defaults to `data/processed/dev_traffic_analytics.csv` and loads cluster results from `data/processed/dev/`. Otherwise it loads `data/processed/traffic_analytics.csv`. To explicitly select a dataset in PowerShell:

```powershell
$env:TRAFFIC_ANALYTICS = "data/processed/dev_traffic_analytics.csv"
python -m streamlit run dashboard/app.py
```

## Tests

```powershell
python -m unittest discover -s tests -v
```
