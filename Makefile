# Makefile for NeuroVox v2.2
PYTHON := .venv/bin/python
PIP := .venv/bin/pip
STREAMLIT := .venv/bin/streamlit
PYTEST := .venv/bin/pytest
export MPLBACKEND := Agg

.PHONY: help setup fetch eda test train-progression train-screening train-real-visits robustness sensitivity benchmark-onnx benchmark-edge explain evaluate check-metrics run-log app docker-build docker-run all clean

help:
	@echo "NeuroVox v2.2 Command Reference:"
	@echo "  make setup            - Install dependencies into .venv"
	@echo "  make fetch            - Ingest and verify all datasets (UCI + Figshare)"
	@echo "  make test             - Run complete unit and integration test suite"
	@echo "  make train-progression- Train Track A progression models & subgroup analysis"
	@echo "  make train-screening  - Train Track B classifier, extended features & harmonisation"
	@echo "  make train-real-visits- Recompute real-clinic-visit ablation and figure"
	@echo "  make robustness       - Run microphone distortion benchmark and tests"
	@echo "  make sensitivity      - Run subject-grouped CV+ and horizon sensitivity"
	@echo "  make benchmark-onnx   - Export ONNX tree model and benchmark latency/memory"
	@echo "  make benchmark-edge   - Measure host ONNX/WAV latency and process RSS (not Pi)"
	@echo "  make explain          - Compute SHAP and temporal biomarker attributions"
	@echo "  make evaluate         - Verify and display consolidated metrics"
	@echo "  make check-metrics    - Check README headline numbers against metrics.json"
	@echo "  make run-log          - Display pipeline execution audit log"
	@echo "  make app              - Launch local Streamlit clinical research application"
	@echo "  make docker-build     - Build production multi-stage Docker container"
	@echo "  make docker-run       - Run containerized application on port 8501"
	@echo "  make all              - Run full reproducible pipeline from end to end"

setup:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install onnx onnxruntime skl2onnx onnxmltools

fetch:
	$(PYTHON) scripts/fetch_data.py

test:
	$(PYTEST) tests/ -v

train-progression:
	$(PYTHON) scripts/train_progression.py

train-screening:
	$(PYTHON) scripts/train_screening.py

train-real-visits:
	$(PYTHON) scripts/real_visits_analysis.py

robustness:
	$(PYTEST) tests/test_robustness.py -v

sensitivity:
	$(PYTHON) scripts/sensitivity_analysis.py

benchmark-onnx:
	$(PYTHON) scripts/benchmark_onnx.py

benchmark-edge:
	$(PYTHON) scripts/benchmark_edge.py

explain:
	NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) scripts/explain.py

evaluate:
	$(PYTHON) scripts/evaluate.py

check-metrics:
	$(PYTHON) scripts/check_metrics_docs.py

run-log:
	@cat artifacts/run_log.jsonl 2>/dev/null || echo "No run log found at artifacts/run_log.jsonl"

app:
	$(STREAMLIT) run app/streamlit_app.py

docker-build:
	docker build -t neurovox:v2.2 .

docker-run:
	docker run -p 8501:8501 --rm neurovox:v2.2

all: fetch test train-progression train-screening train-real-visits sensitivity benchmark-onnx benchmark-edge explain evaluate check-metrics
	@echo "Full NeuroVox v2.2 pipeline successfully executed and validated end-to-end."

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
