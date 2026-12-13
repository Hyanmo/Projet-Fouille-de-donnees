.DEFAULT_GOAL := app
.PHONY: setup setup-data setup-experiments data app test test-data test-experiments
PYTHON ?= python3.11
VENV ?= .venv
APP_PYTHON := $(CURDIR)/$(VENV)/bin/python

$(VENV)/bin/python:
	$(PYTHON) -m venv "$(VENV)"

setup: $(VENV)/bin/python
	"$(APP_PYTHON)" -m pip install -r dashboard/requirements.txt

setup-data: setup
	"$(APP_PYTHON)" -m pip install -r traditional_analysis/requirements.txt

setup-experiments: setup-data
	"$(APP_PYTHON)" -m pip install -r traditional_analysis/requirements-experiments.txt

data:
	"$(APP_PYTHON)" traditional_analysis/run_analysis.py
	"$(APP_PYTHON)" traditional_analysis/run_supplement.py

app:
	cd dashboard && "$(APP_PYTHON)" -m streamlit run app.py --server.address=127.0.0.1

test:
	"$(APP_PYTHON)" -m unittest discover -s agent_system/tests
	"$(APP_PYTHON)" -m unittest discover -s dashboard/tests

test-data:
	PYTHONPATH=traditional_analysis "$(APP_PYTHON)" -m unittest discover -s traditional_analysis/tests -p test_analysis.py
	PYTHONPATH=traditional_analysis "$(APP_PYTHON)" -m unittest discover -s traditional_analysis/tests -p test_business_metrics.py
	PYTHONPATH=traditional_analysis "$(APP_PYTHON)" -m unittest discover -s traditional_analysis/tests -p test_models.py
	PYTHONPATH=traditional_analysis "$(APP_PYTHON)" -m unittest discover -s traditional_analysis/tests -p test_supplement.py

test-experiments:
	PYTHONPATH=traditional_analysis "$(APP_PYTHON)" -m unittest discover -s traditional_analysis/tests
