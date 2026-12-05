PY ?= python

ingest:
	$(PY) -m src.ingest.ingest

check:
	$(PY) -m src.ingest.ingest --check

clean:
	$(PY) -m src.clean.clean

detect:
	$(PY) -m src.detect.detect

holidays:
	$(PY) -m src.external.holidays

weather:
	$(PY) -m src.external.weather

traffy:
	$(PY) -m src.external.traffy

merge:
	$(PY) -m src.merge.merge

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
	$(MAKE) weather
	$(MAKE) holidays
	$(MAKE) traffy
	$(MAKE) merge
	$(MAKE) analyze

.PHONY: all ingest check clean detect holidays weather traffy merge analyze dev-test split-shards run-shard merge-shards dashboard
