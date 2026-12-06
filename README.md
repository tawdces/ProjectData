# Bangkok CCTV Traffic Patterns

Python pipeline and Streamlit dashboard for exploring traffic patterns from Bangkok CCTV images.

## What the pipeline does

1. **Ingest** scans images and parses `camera_id` and Bangkok-local timestamps from filenames or EXIF.
2. **Clean** removes unreadable, blank (all-black or all-white), and byte-identical duplicate images per camera. The camera feeds return 504 all-white frames between 07:00 and 08:59, on which YOLO counts nothing; they are rejected with reason `white`. A progress bar reports scan progress.
3. **Detect** runs pretrained Ultralytics YOLO (default: `yolov8n.pt`) and counts COCO `car`, `motorcycle`, `bus`, and `truck` classes.
4. **Enrich** joins camera locations, hourly Open-Meteo weather and PM2.5/PM10, Thai public holidays, and nearby Traffy Fondue citizen complaints.
5. **Analyze** exports per-camera peaks, camera/hour-matched rain and weekend comparisons, vehicle mix and coverage summaries, external-data correlations, a BMA accident/traffic comparison, and a generated key-findings report.
6. **Dashboard** visualizes traffic over time, peaks, weather, BMA accident counts, clusters, and a vehicle-count heatmap across camera locations.

Vehicle counts are detections per image, not calibrated road density. Congestion labels use a simple per-image threshold (low ≤10, moderate 11–25, high >25); calibrate these for camera view, road geometry, and detection performance before interpreting them.

## Data and privacy

Raw CCTV image files and downloaded model weights stay local and are excluded by `.gitignore`. CSV indexes, shard manifests, detection outputs, and analytics outputs are allowed in git for collaboration and project review. The original `data/external/cctv_info.csv` is ignored because it contains `ip_address`; use the sanitized `data/external/cctv_info_public.csv` for sharing. Both files have the same camera/location columns except the public copy omits `ip_address`. Keep camera metadata available locally at `data/external/cctv_info.csv` for the pipeline. Location columns from the source CSV are retained in analytics, while `ip_address` is dropped during merge.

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

To collect the BMA accident summaries, install Playwright's Chromium browser once:

```powershell
python -m playwright install chromium
```

`requirements.txt` pins PyTorch and adds the PyTorch CUDA 12.6 package index, so pip installs the NVIDIA GPU build instead of the CPU-only one (the GPU build also runs without a GPU). Check that YOLO can use the GPU:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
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
python -m src.external.traffy --start 2026-08-25 --end 2026-08-31
python -m src.merge.merge --detections data/interim/dev_detections.csv --weather data/external/dev_weather.csv --holidays data/external/dev_holidays.csv --output data/processed/dev_traffic_analytics.csv
python -m src.analysis.analyze --input data/processed/dev_traffic_analytics.csv --output-dir data/processed/dev
```

The development sample is useful for validating code and visualizations, not for drawing final conclusions. If the sampled dates do not include a public holiday, the holiday comparison will be unavailable.

## Full dataset: parallel camera shards

For the full 100-camera archive, split work by camera folder: **20 camera folders per shard, 5 shards total** (about 12,000 images per shard, not 20 images). The splitter creates a manifest and an image-index CSV for each shard. It does not duplicate or move the raw images; the index paths refer to the existing `data/raw/images/cctv_images/<camera_id>/` folders.

```powershell
make split-shards
```

Each person/worker cleans their assigned shard, then runs the larger YOLO11m model. Clean and detection CSVs are stored separately under that shard's directory:

```powershell
make run-shard SHARD=1 STAGE=clean
make run-shard-model SHARD=1 MODEL=yolo11m.pt
```

Valid shard numbers are `1` through `5`. Run these commands for each assigned shard; multiple workers can run at the same time if they can all read the raw image folders. Each worker writes only inside its own `data/interim/shards/shard_XX/` folder:

```text
images_index.csv
clean_images_index.csv
rejected_images.csv
detections_yolo11m.csv
```

If workers use separate computers, copy only their assigned camera folders from `data/raw/images/cctv_images/` while preserving the `cctv_images/<camera_id>/` relative paths, and provide that worker with the matching `data/interim/shards/shard_XX/` folder. Raw images and CSV data should be transferred privately, not committed to git.

To resume detection after cleaning has finished, run only the model command:

```powershell
make run-shard-model SHARD=1 MODEL=yolo11m.pt
```

After all five workers finish, validate coverage and combine the YOLO11m CSVs into one input file:

```powershell
make merge-shards-model MODEL=yolo11m.pt
```

This writes `data/interim/detections_yolo11m.csv` and leaves each shard's `detections_yolo11m.csv` intact. The command checks that each manifest image is accounted for exactly once as cleaned or rejected, detections match cleaned paths, and no shards overlap. If a shard is missing or incomplete, it stops with an error; rerun only that shard. The older `make merge-shards` still combines the default `detections.csv` outputs.

After that, the downstream Make targets use `detections_yolo11m.csv` by default:

```powershell
make weather
make holidays
make traffy
make merge
make analyze
```

Weather uses camera coordinates and detection timestamps to call Open-Meteo's historical weather and air-quality APIs; availability and request limits apply. Holidays generates the Thai calendar with the `holidays` package. Weather/AQ comparisons are observational and do not establish causation.

### Traffy Fondue complaints

`make traffy` calls the public Traffy Fondue API (`publicapi.traffy.in.th`) for complaints filed in Bangkok during the detection date range, then counts complaints within 500 m of each camera, overall and by category. It writes:

- `data/external/traffy_tickets.csv`: ticket ID, Bangkok-local timestamp, coordinates, state, and category
- `data/external/traffy_camera_features.csv`: one row per camera with `traffy_total_500m` and `traffy_<category>_500m` counts

The API's problem-type fields are empty for these tickets, so categories (`traffic`, `flooding`, `obstruction`, `sidewalk`, `streetlight`, `road_surface`, `other`) come from Thai keywords in the description. The description, address, and photo URLs are not stored, because free text can contain personal details. Use `--start`/`--end` to set dates, `--radius` to change the 500 m radius, and `--cached` to rebuild camera counts from the saved tickets without calling the API. Camera coordinates come from `cctv_info.csv`, or `cctv_info_public.csv` when that is absent.

`make merge` joins the camera counts, and `make analyze` writes `traffy_correlations.csv`: the Spearman correlation across cameras between mean vehicles detected and nearby complaints. Complaint counts reflect reporting behaviour as well as road conditions, so treat these as associations.

### BMA accident dashboard

`make bma-accidents` uses Playwright to open the [BMA Accidents dashboard](https://accidents-ttd.bangkok.go.th/dashboard), set its visible date filters to the detection date range, and collect the summary data loaded by its charts. The public dashboard's database page requires sign-in, so this collector stores only the summaries available without an account; it does not retrieve individual accident records. The dashboard credits บริษัท กลางคุ้มครองผู้ประสบภัย จำกัด and the Thai Intelligent Traffic Information Center Foundation.

Run `make bma-accidents` before `make analyze`; the full `make all` workflow now runs the collector automatically. If you select Playwright's default Chromium browser, install it once using the Setup instructions above.

The collector writes:

- `data/external/bma_accidents_daily.csv`: daily citywide accident, fatality, injury, and severity totals, plus the district-coded accident subtotal and the remaining unassigned count.
- `data/external/bma_accidents_by_time.csv`: citywide accidents by date and 3-hour time bin, split into accidents with and without deaths.
- `data/external/bma_accidents_by_district.csv`: daily totals for Bangkok districts, including accident, death, injury, and severity measures.
- `data/external/bma_accidents_manifest.json`: source, retrieval time, and date coverage.

`make analyze` joins vehicle counts and accident counts by date and 3-hour time bin. It first averages detections within each camera, then averages across cameras so cameras with more images do not dominate the comparison. It writes `data/processed/bma_accident_traffic_comparison.csv` and descriptive Spearman correlations to `data/processed/bma_accident_traffic_correlations.csv`. The public district summaries omit some accidents that lack a district assignment; the daily CSV reports this gap, and the district CSV fills zero rows for districts represented elsewhere in the selected date range. Accident counts are citywide summaries while vehicle counts represent the project's camera network, so interpret these as temporal associations, not local causal effects. To set a collection range explicitly, run `python -m src.external.bma_accidents --start 2026-08-25 --end 2026-08-31`.

The analysis also writes `condition_adjusted_comparisons.csv` (rain and weekend contrasts matched within camera and hour, with camera-bootstrap intervals), `vehicle_mix.csv`, `daily_coverage.csv`, `hourly_coverage.csv`, and `key_findings.md`. The findings report is also shown in the dashboard. These summaries describe this collection only: it covers one week, has only two weekend days, and the bootstrap intervals capture variation across cameras rather than across days or weeks. Vehicle detections are not calibrated traffic volume, and the comparisons are observational.

### Statistical models (exploratory)

`make analyze` also fits three models, implemented in `src/analysis/models.py`:

- **Count regression**: `count_model_effects.csv` holds a negative binomial regression of total detections per camera/date/hour cell. Images per cell enter as an exposure offset, with camera and hour fixed effects plus rain and weekend indicators. Holiday is added only when it varies. The 21:00 hour is excluded because it is sparsely sampled. Rain is defined two ways (any precipitation, and at least 1 mm/h). Effects are rate ratios with camera-clustered 95% intervals. Each model is refit seven times, once without each date, and `count_model_leave_one_date_out.csv` records those refits. The table also reports Poisson vs. negative binomial dispersion to show the negative binomial is needed.
- **Cluster validation**: `cluster_validation.csv` lists, for k = 2 to 8, the silhouette score and the adjusted Rand index against the full-data clustering. The ARI comes from two resamplings: whole dates resampled with replacement, and 80% of cameras reclustered. `camera_clusters.csv` now adds each camera's silhouette and how consistently it stays with the same cluster-mates across date resamples. `cluster_profiles.csv` gives each cluster's size, level, morning and evening peaks, weekend/workday ratio, and example locations. The dashboard still uses k = 4.
- **Spatial analysis**: `spatial_autocorrelation.csv` reports global Moran's I with permutation p-values, using 5-nearest-neighbour weights from camera coordinates, for mean detections and the Traffy totals. `spatial_hotspots.csv` holds local Moran's I per camera: HH/LL/HL/LH labels at p < 0.05, plus Benjamini–Hochberg q-values. Traffy counts are fixed-radius buffers, so neighbouring cameras share complaints and correlate by construction.

- **Daily-shape clusters**: `camera_shape_clusters.csv`, `shape_cluster_validation.csv` and `shape_cluster_profiles.csv`. Each camera's 06:00–20:59 profile is divided by its own mean, so these clusters group cameras by when traffic happens rather than how much. The cluster count is the one with the best silhouette, and validation uses the same resampling as above. The profiles include the ratio of 19–20h detections to 15–17h detections.
- **Darkness check**: run `make luminance` once to sample one image per camera/date/hour and record its mean luminance in `data/interim/image_luminance.csv`. This needs the local raw images; the CSV itself can be shared. `make analyze` then writes `brightness_check.csv`, which tests whether evening drops in detections follow image darkness: across cameras, and within the same camera and hour across dates. It also adds luminance to the shape-cluster profiles.

- **Descriptive insights**: `src/analysis/insights.py` adds four tables. `weekend_by_period.csv` gives the weekend vs. workday change by part of the day, matched within camera and hour, with camera-bootstrap intervals. `vehicle_mix_by_hour.csv` and `evening_vehicle_mix.csv` give the detected class mix by hour, and before vs. after 19:00. `camera_rankings.csv` ranks every camera by mean detections, with its location and share of moderate or high frames. `key_findings.md` summarises these under "New insights", reports how stable camera rankings are from day to day, and adds a "Data quality" section built from `rejected_images.csv`.

The independent unit for day-level effects is the date, not the image. With one week of data, read these results as exploratory. They describe patterns, not causes or forecasts.

The unsharded `make all` target remains available for a single-machine full run with the default YOLOv8 detector; it explicitly uses `detections.csv`. For the team/sharded YOLO11m workflow, use the commands above instead.

## Rerun detection with a larger YOLO model

The merged results use `yolov8n.pt`, which misses many small, distant, and night-time vehicles. To rerun YOLO on all 60,815 cleaned images with another model on a computer with an NVIDIA GPU, without touching the team's `detections.csv`:

1. Install the requirements (they include the CUDA build of PyTorch) and check the GPU is visible:

   ```powershell
   pip install -r requirements.txt
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

   If this prints `False` because an older CPU build was already installed, run `pip install --force-reinstall -r requirements.txt`.

2. Put all 100 camera folders under `data/raw/images/cctv_images/<camera_id>/`, then check none is missing (expect `missing 0`):

   ```powershell
   python -c "import pandas as pd; from pathlib import Path; d=pd.read_csv('data/interim/clean_images_index.csv'); print('images', len(d), 'missing', sum(not (Path('data/raw/images')/p).is_file() for p in d.path))"
   ```

3. Run the model. The weights download on first use, and the output goes to `data/interim/detections_<model>.csv`:

   ```powershell
   make detect-model MODEL=yolo11m.pt
   ```

   Without GNU Make: `python -m src.detect.detect --model yolo11m.pt --device 0 --batch-size 32 --output data/interim/detections_yolo11m.csv`. If CUDA runs out of memory, add `BATCH=16` (or `--batch-size 16`). Use `MODEL=yolo11s.pt` for a faster, smaller model.

4. Check the output (expect `rows 60815 dupes 0`), then commit **only** that file. Never `git add .`: it would publish raw images or the camera CSV with IP addresses.

   ```powershell
   python -c "import pandas as pd; d=pd.read_csv('data/interim/detections_yolo11m.csv'); print('rows', len(d), 'dupes', d.path.duplicated().sum(), 'mean vehicles', round(d.vehicle_count.mean(),2))"
   git pull
   git add data/interim/detections_yolo11m.csv
   git commit -m "data: add yolo11m detections for all images"
   git push
   ```

**Splitting the run between people.** Each person needs only the camera folders of their shard (listed in `data/interim/shards/manifest.csv`) and runs the detect stage for it. The output goes to `shard_XX/detections_<model>.csv`; the existing `detections.csv` is untouched:

```powershell
make run-shard-model SHARD=1 MODEL=yolo11m.pt
git add data/interim/shards/shard_01/detections_yolo11m.csv
git commit -m "data: add shard 01 yolo11m detections"
git pull
git push
```

Without GNU Make: `python -m src.partition.run_shard --shard 1 --stage detect --model yolo11m.pt --device 0 --batch-size 32 --detections-name detections_yolo11m.csv`. Everyone must use the same `MODEL`. When all five shard files are pushed, one person runs `make merge-shards-model MODEL=yolo11m.pt`, which checks every shard and writes only `data/interim/detections_yolo11m.csv`. The `weather`, `holidays`, `traffy`, and `merge` targets now use that combined YOLO11m file by default; `make all` explicitly stays on YOLOv8 `detections.csv`.

## Dashboard

```powershell
make dashboard
```

When full analytics exist, the dashboard defaults to `data/processed/traffic_analytics.csv`. If the full table does not exist, it falls back to `data/processed/dev_traffic_analytics.csv` and reads cluster results from `data/processed/dev/`. To explicitly select a dataset in PowerShell:

```powershell
$env:TRAFFIC_ANALYTICS = "data/processed/dev_traffic_analytics.csv"
python -m streamlit run dashboard/app.py
```

The dashboard shows the generated key findings and, when BMA accident comparison outputs are available, a scatter plot by date/time bin and its descriptive correlations.

### YOLO Viewer page

The dashboard sidebar also has a **YOLO Viewer** page. Pick a camera and image (or press **Random image**), and it shows the original image beside YOLO's boxes, the counts stored by the pipeline, each box's confidence and size, and that hour's rain, PM2.5, and nearby Traffy complaints. Filters select day or evening/night images, rain of at least 0.5 mm, or a range of stored counts. Sliders change the confidence threshold and YOLO input size, to see whether looser settings find vehicles the pipeline missed (the pipeline used 0.25 and 640).

The page runs YOLO live, so it needs the raw images under `data/raw/images/cctv_images/<camera_id>/` on the computer running the dashboard; it only lists images found there.

## Tests

```powershell
python -m unittest discover -s tests -v
```
