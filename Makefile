.DEFAULT_GOAL := app
.PHONY: setup setup-data setup-experiments data sentiment-v2 app test test-data test-experiments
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

sentiment-v2:
	@test -n "$(ANNOTATIONS)" || { echo "Provide ANNOTATIONS=/path/to/local-v2.csv"; exit 2; }
	"$(APP_PYTHON)" traditional_analysis/run_retrain_v2.py --annotations "$(ANNOTATIONS)"

app:
	cd dashboard && "$(APP_PYTHON)" -m streamlit run app.py --server.address=127.0.0.1

test:
	"$(APP_PYTHON)" -m unittest discover -s agent_system/tests
	"$(APP_PYTHON)" -m unittest discover -s dashboard/tests

test-data:
	PYTHONPATH=traditional_analysis "$(APP_PYTHON)" -m unittest discover -s traditional_analysis/tests -p test_basket.py
	PYTHONPATH=traditional_analysis "$(APP_PYTHON)" -m unittest discover -s traditional_analysis/tests -p test_analysis.py
	PYTHONPATH=traditional_analysis "$(APP_PYTHON)" -m unittest discover -s traditional_analysis/tests -p test_business_metrics.py
	PYTHONPATH=traditional_analysis "$(APP_PYTHON)" -m unittest discover -s traditional_analysis/tests -p test_models.py
	PYTHONPATH=traditional_analysis "$(APP_PYTHON)" -m unittest discover -s traditional_analysis/tests -p test_supplement.py

test-experiments:
	PYTHONPATH=traditional_analysis "$(APP_PYTHON)" -m unittest discover -s traditional_analysis/tests
