# NeuroVox: Time-Aware Explainable ML for Predicting Motor Symptom Progression in Early Parkinson's Disease Using Voice Biomarkers

> [!CAUTION]
> **Academic Prototype Disclaimer**  
> This software and associated models are research prototypes developed for educational and academic exploration. They are **NOT** medical devices, are not cleared by the FDA or CE-IVD, and must **NEVER** be used to diagnose, treat, or manage Parkinson's Disease or any other health condition. Always consult a qualified medical professional for health concerns.

---

## 1. Project Overview

NeuroVox advances machine learning for Parkinson's Disease by addressing the critical gap between one-shot binary voice screening and **longitudinal motor symptom progression modeling**.

* **Track A (Core Focus):** Longitudinal progression modeling predicting motor symptom severity (`motor_UPDRS`) over time from longitudinal acoustic voice biomarkers using the UCI Parkinson's Telemonitoring cohort ($N = 42$, 5,875 recordings).
* **Track B (Secondary Screening):** Rigorous voice screening classifier (PD vs. Healthy) from raw voice recordings, benchmarked against external domain shift and evaluated strictly with subject-grouped cross-validation.

---

## 2. Directory Layout

```text
Major_Project/
├── README.md                 # Project documentation and summary
├── pyproject.toml            # Python package specifications
├── requirements.txt          # Python dependencies
├── config.yaml               # Centralized configuration parameters
├── Makefile                  # Automation and reproducibility commands
├── .env.example              # Template for environment variables (gitignored .env)
├── .gitignore                # Git exclusions (data/, caches, env)
├── legacy/
│   └── neuro_vox_1.py        # Preserved reference Colab prototype
├── data/
│   ├── raw/                  # Downloaded raw datasets (gitignored)
│   └── processed/            # Feature-engineered representations (gitignored)
├── scripts/
│   ├── fetch_data.py         # Idempotent, checksummed dataset downloader
│   ├── train_progression.py  # Track A progression training and nested CV
│   ├── train_screening.py    # Track B screening and domain shift
│   └── evaluate.py           # Evaluation metric aggregation
├── src/
│   ├── data/                 # Data loading and validation
│   ├── features/             # Time-aware feature engineering & Parselmouth DSP
│   ├── models/               # Clinical baselines, LMM, tree ensembles
│   ├── explain/              # Time-aware SHAP attribution and timelines
│   └── utils/                # Configuration and logging utilities
├── app/
│   ├── streamlit_app.py      # Multi-tab NeuroVox Streamlit application
│   └── components/           # Streamlit UI modules (styling, charts)
├── notebooks/                # Exploratory notebooks (01_eda.ipynb)
├── tests/                    # Pytest test suite
├── artifacts/                # Saved models, metrics JSON, feature lists
├── reports/figures/          # Generated SHAP and trajectory plots
└── docs/                     # Data card, data notes, model card, methods
```

---

## 3. Quick Start

### 3.1 Setup Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
make setup
```

### 3.2 Ingest Data
```bash
make fetch
```

### 3.3 Run Tests
```bash
make test
```

### 3.4 Launch Application
```bash
make app
```
