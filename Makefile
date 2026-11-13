# Makefile for NeuroVox
PYTHON := .venv/bin/python
PIP := .venv/bin/pip
STREAMLIT := .venv/bin/streamlit
PYTEST := .venv/bin/pytest

.PHONY: help setup fetch eda test train-progression train-screening explain evaluate app all clean

help:
	@echo "NeuroVox Command Reference:"
	@echo "  make setup            - Install dependencies into .venv"
	@echo "  make fetch            - Ingest and verify all datasets"
	@echo "  make test             - Run unit and integration tests with pytest"
	@echo "  make train-progression- Train Track A longitudinal progression models"
	@echo "  make train-screening  - Train Track B screening classifier and shift tests"
	@echo "  make explain          - Compute SHAP and temporal explainability"
	@echo "  make evaluate         - Generate full metrics tables"
	@echo "  make app              - Launch local Streamlit application"
	@echo "  make all              - Run full reproducible pipeline from end to end"

setup:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

fetch:
	$(PYTHON) scripts/fetch_data.py

test:
	$(PYTEST) tests/ -v

train-progression:
	$(PYTHON) scripts/train_progression.py

train-screening:
	$(PYTHON) scripts/train_screening.py

explain:
	$(PYTHON) scripts/explain.py

evaluate:
	$(PYTHON) scripts/evaluate.py

app:
	$(STREAMLIT) run app/streamlit_app.py

all: fetch test train-progression train-screening explain evaluate
	@echo "Pipeline successfully executed from end to end."

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
