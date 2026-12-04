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

merge:
	$(PY) -m src.merge.merge

analyze:
	$(PY) -m src.analysis.analyze

dashboard:
	$(PY) -m streamlit run dashboard/app.py

all:
	$(MAKE) ingest
	$(MAKE) clean
	$(MAKE) detect
	$(MAKE) holidays
	$(MAKE) merge
	$(MAKE) analyze

.PHONY: all ingest check clean detect holidays weather merge analyze dashboard
