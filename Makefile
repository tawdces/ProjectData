PY ?= python
DETECTIONS ?= data/interim/detections_yolo11m.csv

ingest:
	$(PY) -m src.ingest.ingest

check:
	$(PY) -m src.ingest.ingest --check

clean:
	$(PY) -m src.clean.clean

detect:
	$(PY) -m src.detect.detect

holidays:
	$(PY) -m src.external.holidays --detections $(DETECTIONS)

weather:
	$(PY) -m src.external.weather --detections $(DETECTIONS)

traffy:
	$(PY) -m src.external.traffy --detections $(DETECTIONS)

bma-accidents:
	$(PY) -m src.external.bma_accidents --detections $(DETECTIONS)

# Rerun YOLO on every cleaned image with another model, into a separate file:
#   make detect-model MODEL=yolo11m.pt   ->  data/interim/detections_yolo11m.csv
MODEL ?= yolo11m.pt
DEVICE ?= 0
BATCH ?= 32
detect-model:
	$(PY) -m src.detect.detect --model $(MODEL) --device $(DEVICE) --batch-size $(BATCH) --output data/interim/detections_$(basename $(MODEL)).csv

# Split the larger-model run by shard (each person runs their SHARD, then one person merges):
#   make run-shard-model SHARD=1 MODEL=yolo11m.pt  ->  shard_01/detections_yolo11m.csv
#   make merge-shards-model MODEL=yolo11m.pt       ->  data/interim/detections_yolo11m.csv
run-shard-model:
	$(PY) -m src.partition.run_shard --shard $(SHARD) --stage detect --model $(MODEL) --device $(DEVICE) --batch-size $(BATCH) --detections-name detections_$(basename $(MODEL)).csv

merge-shards-model:
	$(PY) -m src.partition.merge_shards --detections-name detections_$(basename $(MODEL)).csv

merge:
	$(PY) -m src.merge.merge --detections $(DETECTIONS)

# Sample one image per camera/date/hour and record its brightness (needs raw images).
luminance:
	$(PY) -m src.analysis.brightness

analyze:
	$(PY) -m src.analysis.analyze

dev-test:
	$(PY) -m src.ingest.ingest
	$(PY) -m src.clean.clean --limit 1000 --output data/interim/dev_clean_images_index.csv --rejected data/interim/dev_rejected_images.csv
	$(PY) -m src.detect.detect --input data/interim/dev_clean_images_index.csv --output data/interim/dev_detections.csv
	$(PY) -m src.merge.merge --detections data/interim/dev_detections.csv --output data/processed/dev_traffic_analytics.csv
	$(PY) -m src.analysis.analyze --input data/processed/dev_traffic_analytics.csv --output-dir data/processed/dev

split-shards:
	$(PY) -m src.ingest.ingest
	$(PY) -m src.partition.split --cameras-per-shard 20

run-shard:
	$(PY) -m src.partition.run_shard --shard $(SHARD) --stage $(if $(STAGE),$(STAGE),all)

merge-shards:
	$(PY) -m src.partition.merge_shards

dashboard:
	$(PY) -m streamlit run dashboard/app.py

all:
	$(MAKE) ingest
	$(MAKE) clean
	$(MAKE) detect
	$(MAKE) weather DETECTIONS=data/interim/detections.csv
	$(MAKE) holidays DETECTIONS=data/interim/detections.csv
	$(MAKE) traffy DETECTIONS=data/interim/detections.csv
	$(MAKE) bma-accidents DETECTIONS=data/interim/detections.csv
	$(MAKE) merge DETECTIONS=data/interim/detections.csv
	$(MAKE) analyze

.PHONY: all ingest check clean detect detect-model run-shard-model merge-shards-model holidays weather traffy bma-accidents merge luminance analyze dev-test split-shards run-shard merge-shards dashboard
