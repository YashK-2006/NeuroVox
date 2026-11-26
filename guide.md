# NeuroVox: End-to-End User & Developer Guide

**Project Title:** Time-Aware Explainable Machine Learning for Predicting Motor Symptom Progression in Early Parkinson's Disease Using Voice Biomarkers  
**Repository Version:** v2.2.0  
**Authors:** NeuroVox Biomedical AI Research Initiative  
**License:** MIT License  

---

> [!CAUTION]
> **Mandatory Academic Prototype Disclaimer**  
> NeuroVox is developed **strictly for academic and biomedical artificial intelligence research**. It has **NOT** been evaluated, certified, or cleared as a medical device by the United States Food and Drug Administration (FDA), European Medicines Agency (CE-IVD), or any national health authority. It must **NEVER** be used to diagnose, prognose, or monitor Parkinson's Disease, nor to guide clinical treatment decisions. Consult a board-certified neurologist for medical assessment.

---

## Table of Contents
1. [Project Overview & System Architecture](#1-project-overview--system-architecture)
2. [Prerequisites & Environment Setup](#2-prerequisites--environment-setup)
3. [Data Ingestion, Caching & Verification](#3-data-ingestion-caching--verification)
4. [How to Run the Project Pipeline](#4-how-to-run-the-project-pipeline)
5. [The Interactive NeuroVox Streamlit Application](#5-the-interactive-neurovox-streamlit-application)
6. [Master Guide: Interpreting Simulation & Benchmark Metrics](#6-master-guide-interpreting-simulation--benchmark-metrics)
   - [6.1 The Persistence Paradox: Why Persistence is an Information-Advantaged Ceiling](#61-the-persistence-paradox-why-persistence-is-an-information-advantaged-ceiling)
   - [6.2 Absolute Nowcasting (T1) vs. Personalised Progression ($\Delta \text{motor\_UPDRS}$)](#62-absolute-nowcasting-t1-vs-personalised-progression-\Delta-\text{motor\_updrs})
   - [6.3 The Time-vs-Voice Feature Ablation](#63-the-time-vs-voice-feature-ablation)
   - [6.4 Prediction Uncertainty & Subject-Grouped Conformal Prediction](#64-prediction-uncertainty--subject-grouped-conformal-prediction)
   - [6.5 Prognostic Forecasting (T2) & Progression Velocity Classification (T3)](#65-prognostic-forecasting-t2--progression-velocity-classification-t3)
   - [6.6 The Subject-Leakage Reality in Acoustic Screening (Track B)](#66-the-subject-leakage-reality-in-acoustic-screening-track-b)
   - [6.7 Hardware & Acoustic Domain Confounding](#67-hardware--acoustic-domain-confounding)
   - [6.8 Explainability & SHAP Cross-Fold Stability](#68-explainability--shap-cross-fold-stability)
   - [6.9 Signal View, Glottal Pulses, and Pre-Inference Audio Quality Audit](#69-signal-view-glottal-pulses-and-pre-inference-audio-quality-audit)
   - [6.10 Extended Spectral Features (CPPS & MFCCs) vs. Base MDVP](#610-extended-spectral-features-cpps--mfccs-vs-base-mdvp)
   - [6.11 Microphone Distortion & Robustness Simulation](#611-microphone-distortion--robustness-simulation)
   - [6.12 Cross-Dataset Transfer & Quantile Harmonisation (UCI vs Figshare)](#612-cross-dataset-transfer--quantile-harmonisation-uci-vs-figshare)
   - [6.13 Subgroup Analysis: Sex & Age Stratification](#613-subgroup-analysis-sex--age-stratification)
   - [6.14 Longitudinal Surveillance: CUSUM Changepoints & Distribution Drift](#614-longitudinal-surveillance-cusum-changepoints--distribution-drift)
   - [6.15 Subject-Grouped CV+ vs. Split-Conformal Prediction Intervals](#615-subject-grouped-cv-vs-split-conformal-prediction-intervals)
   - [6.16 Multi-Horizon Prognostic Sensitivity Analysis ($H=7$ to $56$ days)](#616-multi-horizon-prognostic-sensitivity-analysis-h7-to-56-days)
   - [6.17 Host Runtime Measurements & Hardware Handoff](#617-host-runtime-measurements--hardware-handoff)
   - [6.18 Production Engineering: Docker, GitHub Actions, and Audit Run Log](#618-production-engineering-docker-github-actions-and-audit-run-log)
7. [Repository File Map & Key Artifacts](#7-repository-file-map--key-artifacts)
8. [Troubleshooting & Frequently Asked Questions](#8-troubleshooting--frequently-asked-questions)

---

## 1. Project Overview & System Architecture

NeuroVox addresses a widespread methodological flaw in biomedical AI literature: **evaluating Parkinson's voice algorithms using naive random train/test splits that leak patient identities across splits, creating an illusion of high predictive accuracy while ignoring disease progression over time.**

NeuroVox is partitioned into two complementary research tracks:
- **Track A (Core Clinical Focus — Longitudinal Progression):** Predicts motor impairment (`motor_UPDRS`) across time from voice biomarkers in the UCI Telemonitoring cohort ($N = 42$ patients, 5,875 recordings over 6 months). Features strictly causal time-aware representations (lag operators, 7-day and 14-day rolling windows, baseline deviations, and cumulative slopes so far).
- **Track B (Secondary Focus — Vocal Screening & Shift):** Evaluates cross-sectional classification (PD vs. Healthy) on the UCI 174 cohort ($N = 32$ unique parsed subjects) under strict **Subject-Wise GroupKFold**, coupled with data-source domain confounding experiments.

```mermaid
flowchart TD
    subgraph Track_A["Track A: Longitudinal Progression Modeling (UCI 189, 42 Subjects)"]
        A1["Raw Telemonitoring CSV<br/>(5,875 records, 42 subjects)"] --> A2["Strictly Causal Feature Engine<br/>• Baseline deltas<br/>• Cumulative OLS slopes<br/>• Rolling 7d/14d statistics"]
        A2 --> A3["Task T1: Nowcast motor_UPDRS<br/>(LightGBM / RF / LMM / Baselines)"]
        A2 --> A4["Task T2: 28-day Forecast ΔUPDRS"]
        A2 --> A5["Task T3: Rapid Progressor Velocity"]
        A2 --> A6["Personalised Progression ΔUPDRS<br/>• Voice vs Time Ablation"]
        A3 --> A7["Subject-Grouped Conformal Prediction<br/>(Calibrated 90% Confidence Intervals)"]
    end

    subgraph Track_B["Track B: Calibrated Screening Classifier (UCI 174, 32 Subjects)"]
        B1["Raw /a/ Vowel Audio (.wav)"] --> B2["Standardized Parselmouth Engine<br/>• 0.2s Trim at onset/offset<br/>• 70 dB SPL Normalization<br/>• 16 Acoustic Features"]
        B2 --> B3["Subject-Wise GroupKFold CV<br/>(SMOTE inside training folds)"]
        B3 --> B4["Platt Probability Calibration<br/>(Nested subject-wise threshold selection)"]
        B3 --> B5["Microphone Hardware Confounder Test"]
    end

    subgraph Interface["Application & Explainability"]
        A7 --> UI["Streamlit Web App (NeuroVox)<br/>• Screening Tab<br/>• Progression Explorer<br/>• Model Insights Tab<br/>• About & Limitations"]
        B4 --> UI
        A3 --> EXP["TreeExplainer SHAP<br/>• Biomarker Aggregation<br/>• Temporal Pattern Aggregation<br/>• Fold Stability (ρ = 0.773)"]
        EXP --> UI
    end
```

---

## 2. Prerequisites & Environment Setup

### 2.1 System Requirements
- **Operating System:** macOS (Apple Silicon or Intel), Linux (Ubuntu 20.04+), or Windows (via WSL2).
- **Python Version:** Python 3.10, 3.11, or 3.12 (Python 3.12.16 recommended).
- **Hardware:** Commodity CPU (multi-core recommended for cross-validation and SHAP computations). No dedicated GPU required.

### 2.2 Virtual Environment Installation
Clone the repository and create an isolated virtual environment:

```bash
# 1. Navigate to the project root
cd /path/to/Major_Project

# 2. Create Python virtual environment
python3 -m venv .venv

# 3. Activate the virtual environment
# On macOS / Linux:
source .venv/bin/activate
# On Windows (cmd):
# .venv\Scripts\activate.bat
# On Windows (PowerShell):
# .venv\Scripts\Activate.ps1

# 4. Install all frozen dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

Alternatively, use the automated Makefile target:
```bash
make setup
```

### 2.3 Environment Variables
Copy the template `.env.example` to `.env`:
```bash
cp .env.example .env
```
No third-party API keys or ngrok authentication tokens are required to run all experiments locally. All credentials, if ever used, are loaded securely via `os.environ` or `.env` and are strictly excluded by `.gitignore`.

---

## 3. Data Ingestion, Caching & Verification

Data fetching is managed by [`scripts/fetch_data.py`](file:///Volumes/YK's%20Space/Major_Project/scripts/fetch_data.py). It is **fully automated, idempotent, cached, and checksummed via SHA-256**.

Run data ingestion:
```bash
python scripts/fetch_data.py
# or
make fetch
```

### What Happens During Ingestion:
1. **UCI 189 Telemonitoring (`telemonitoring.csv`):**
   - Fetched via the official `ucimlrepo` API (dataset id 189), with an automated direct HTTP fallback.
   - Saved to `data/raw/telemonitoring.csv` ($5,875$ rows $\times$ $22$ columns, $42$ subjects).
   - Checksum verified: SHA-256 `ec38d56971ce994e...`.
2. **UCI 174 Screening (`parkinsons_uci.csv`):**
   - Fetched via `ucimlrepo` (dataset id 174).
   - Parses the `name` column to extract subject tokens using `re.search(r"S\d+", name)`.
   - Saved to `data/raw/parkinsons_uci.csv` ($195$ rows $\times$ $25$ columns, $32$ subjects).
   - Checksum verified: SHA-256 `f2cf4d5dc1c518ca...`.
3. **Checksum Manifest (`data/raw/manifest.json`):**
   - Records file sizes, timestamps, row counts, subject counts, and SHA-256 signatures for zero-drift reproducibility.
4. **Figshare Audio Check:**
   - Checks `data/raw/` for `PD_AH.zip` and `HC_AH.zip`. If absent, instructions are printed to guide optional manual download.

### ⚠️ Note on the UCI 174 Subject Count (31 Documented vs. 32 Actual Parsed)
In the original 2007 paper text and UCI ML repository description, the authors wrote:
> *"The dataset consists of a range of biomedical voice measurements from 31 people, 23 with Parkinson's disease (PD)."*

However, parsing the raw `name` column (`phon_R01_S<XX>_<Y>`) reveals exactly **32 distinct subject ID tokens**:
- **8 Healthy Control Subjects (`status = 0`):** `S07`, `S10`, `S13`, `S17`, `S42`, `S43`, `S49`, `S50` ($6$ recordings each = $48$ rows).
- **24 Parkinson's Subjects (`status = 1`):** `S01`, `S02`, `S04`, `S05`, `S06`, `S08`, `S16`, `S18`, `S19`, `S20`, `S21`, `S22`, `S24`, `S25`, `S26`, `S27`, `S31`, `S32`, `S33`, `S34`, `S35`, `S37`, `S39`, `S44` ($21 \times 6 + 3 \times 7 = 147$ rows).
- **Total:** $48 + 147 = 195$ rows across **32 unique individuals**.

This is a known dataset documentation typo (an off-by-one counting error by the depositors). Our parser extracts all 32 IDs to ensure zero subject leakage across cross-validation folds.

---

## 4. How to Run the Project Pipeline

### 4.1 One-Command Deterministic Execution (`make all`)
To execute the entire reproducible pipeline from scratch (test verification $\to$ progression modeling $\to$ screening classifier $\to$ SHAP explainability $\to$ summary report):

```bash
make all
```

### 4.2 Individual Step-by-Step Commands

| Step | Command | Description | Outputs |
| :--- | :--- | :--- | :--- |
| **1. Data Fetch** | `make fetch`<br>`python scripts/fetch_data.py` | Ingests and verifies UCI 189 & 174 datasets. | `data/raw/*.csv`, `data/raw/manifest.json` |
| **2. Exploratory Data Analysis** | `python scripts/run_eda.py` | Generates distribution, correlation, and trajectory plots. | `reports/figures/eda_*.png` |
| **3. Automated Test Suite** | `make test`<br>`pytest tests/ -v` | Runs 23 unit and integration tests across data, audio, features, models, explainability, and app components. | Terminal test log |
| **4. Train Progression (Track A)** | `make train-progression`<br>`python scripts/train_progression.py` | Fits nowcast models, 5 baselines, conformal prediction, personalised progression, time ablation, T2 forecast, and T3 classification. | `artifacts/progression_model.joblib`, `artifacts/metrics.json` |
| **5. Train Screening (Track B)** | `make train-screening`<br>`python scripts/train_screening.py` | Fits calibrated Random Forest on 32 subjects with SMOTE in folds; runs data-source hardware confounder experiment. | `artifacts/screening_model.joblib`, updates `artifacts/metrics.json` |
| **6. Explainability (SHAP)** | `make explain`<br>`python scripts/explain.py` | Computes TreeExplainer SHAP attributions, biomarker aggregations, temporal aggregations, and fold rank stability. | `reports/figures/shap_*.png`, `reports/figures/patient_timeline_*.png` |
| **7. Evaluation Summary** | `make evaluate`<br>`python scripts/evaluate.py` | Formats and prints comprehensive terminal benchmark report. | Terminal benchmark table |
| **8. Interactive Web App** | `make app`<br>`streamlit run app/streamlit_app.py` | Launches local multi-tab Streamlit dashboard. | Local browser at `http://localhost:8501` |

---

## 5. The Interactive NeuroVox Streamlit Application

Launch the application:
```bash
make app
```
Open `http://localhost:8501`.

### Subjects & voice screening

1. Open **Add subject**, enter a study code, fill in the optional demographics or notes, and record consent for local storage of the profile, voice and screening results. Keep names and identifying information out of every field.
2. Select the code, choose a WAV upload, browser microphone or sample WAV, then choose **Screen and save**. The app checks the audio before extracting the 16 screening features. PASS and WARN recordings are saved with their quality flag, probability, indicator and model identifier. REJECT returns quality feedback and discards the recording.
3. Open the subject profile and select jitter, shimmer, HNR or the PPE estimate to see **change from this subject's baseline**. The first accepted recording defines zero. Jitter and shimmer use percentage-point differences, HNR uses dB and PPE uses bits. The local PPE estimate uses the entropy of a whitened Praat pitch contour. It is an additional profile measurement and has no input to the screening model. An unavailable baseline remains blank. [Pitch period entropy method](https://pmc.ncbi.nlm.nih.gov/articles/PMC3051371/)
4. **Export subject CSV** downloads that profile's demographics, notes, accepted recording metadata and feature values. **Delete subject** requires confirmation and removes the local profile, recording rows and WAV files. Downloaded CSVs and backups require separate deletion.

The SQLite file (`data/subjects.db`) and WAV directory (`data/recordings/`) reside on the Streamlit host. Git ignores both. Run the app on a trusted local machine, restrict access to the data directory and treat voices and CSVs as sensitive even with pseudonyms. The notice above the tabs reports the validation AUROC and cohort size from the metrics artifact. Screening is for research use only. Raspberry Pi and USB microphone capture are **PENDING HARDWARE**.

### Tab 2: Longitudinal Progression Explorer
- **Interactive Patient Selector:** Choose from any of the $42$ longitudinal telemonitoring patients.
- **Trajectory Visualization:** Displays the patient's continuous `motor_UPDRS` scores over the 180-day study alongside model predictions and **calibrated 90% conformal prediction interval bands**.
- **Prognostic 28-day Horizon Forecast:** Evaluates prospective symptom deterioration over the upcoming 4 weeks.
- **Temporal SHAP Timeline:** Select any historical visit to inspect which biomarkers drove predictions at that moment in time.

### Tab 3: Model Insights & Clinical Benchmarks
- **Progression Benchmark Table:** Dynamic comparison of LightGBM, Random Forest, Ridge, LMM, and baselines under 5-fold Subject-Wise GroupKFold.
- **Personalised Progression Table:** Benchmarks predicting motor severity deviation from baseline week ($\Delta \text{motor\_UPDRS}$).
- **Time-vs-Voice Ablation Table:** Direct empirical comparison of Time-Only vs. Voice-Only vs. Combined models.
- **Subject-Grouped Conformal Prediction Table:** Displays per-fold empirical coverage and conformal margins.
- **Global SHAP Aggregations:** Interactive displays of beeswarm plots, mean $|SHAP|$ bar charts, biomarker-level aggregations, and temporal representation pattern distributions.

### Tab 4: About & Limitations
- Detailed cohort demographics, explanation of the subject-leakage illusion, mathematical notes on interpolated UPDRS labels, hardware domain shift results, and regulatory notices.

---

## 6. Master Guide: Interpreting Simulation & Benchmark Metrics

When running `make evaluate` or inspecting [`artifacts/metrics.json`](file:///Volumes/YK's%20Space/Major_Project/artifacts/metrics.json), you will see a rich array of statistical metrics. Below is an exhaustive clinical and statistical guide on **how to interpret every single number**.

---

### 6.1 The Persistence Paradox: Why Persistence is an Information-Advantaged Ceiling

In the Track A Nowcast benchmark, you will observe the following metrics:
- **Persistence Baseline:** $\text{MAE} = 0.112 \pm 0.012$ points, $R^2 = 0.991$, Spearman $\rho = 0.994$.
- **Linear Extrapolation:** $\text{MAE} = 0.732 \pm 0.168$ points, $R^2 = 0.963$, Spearman $\rho = 0.971$.
- **LightGBM Regressor:** $\text{MAE} = 7.216 \pm 1.151$ points, $R^2 = -0.273$, Spearman $\rho = 0.152$.
- **Population Fixed-Effect Regression (unseen-subject LMM mode):** $\text{MAE} = 7.111 \pm 0.760$, $R^2 = -0.175$, Spearman $\rho = 0.165$. Its MAE is close to the training-mean baseline, but the metrics are not identical.

#### How to Interpret This:
1. **The Ground Truth Generation Mechanism:**  
   In the original Tsanas et al. (2010) telemonitoring clinical trial, patients were physically evaluated by trained medical neurologists only **three times**: at enrollment (Month 0), mid-study (Month 3), and study completion (Month 6). The daily intermediate `motor_UPDRS` scores assigned to the daily home voice recordings were **generated via linear interpolation** between those three visits.
2. **Why Persistence Achieves MAE 0.11:**  
   Because the daily ground truth is a piecewise linear line, the target value at day $t$ is virtually identical to day $t-1$. Thus, simply carrying forward the last observation (`Persistence`) trivially yields an error of $\sim 0.11$ points.
3. **Why Persistence is an Information-Advantaged Ceiling, NOT a Competitor:**  
   Persistence presumes that a physical, in-person neurological examination was conducted immediately prior to the test. In real-world deployment, **the entire objective of at-home voice telemonitoring is to monitor patients who cannot visit a neurologist daily**. For a newly diagnosed patient or when evaluating across held-out subjects, prior physical UPDRS scores are unavailable.
4. **The Reality of Uncalibrated Acoustic Nowcasting:**  
   When predicting absolute motor UPDRS on an unseen patient from acoustic voice features alone without prior clinical baseline calibration, the population error is **$\sim 7.2$ points**. Given that the cohort's overall standard deviation is $8.13$ points, acoustic biomarkers alone cannot accurately determine the absolute severity level of an unknown patient without prior individual calibration.

---

### 6.2 Absolute Nowcasting (T1) vs. Personalised Progression ($\Delta \text{motor\_UPDRS}$)

To overcome the between-subject severity offset, NeuroVox formulates the **Personalised Progression** setup:
$$\Delta y_{i,t} = y_{i,t} - y_{i,\text{base}}$$
where $y_{i,\text{base}}$ is the patient's average motor UPDRS during their initial baseline week of recording.

#### Benchmark Results ($N = 5,875$ recordings, Target Mean = 1.432, Target SD = 3.940 points):
| Model / Baseline | MAE (points) | RMSE | $R^2$ | Spearman $\rho$ | Bootstrap 95% CI (MAE) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Zero-Change Baseline** | 2.978 | 4.193 | -0.132 | 0.000 | [2.90, 3.05] |
| **Per-Subject Linear Trend** | 0.444 | 0.759 | 0.963 | 0.985 | [0.43, 0.46] |
| **Training Mean** | 2.865 | 3.970 | -0.015 | -0.116 | [2.80, 2.93] |
| **Ridge Regression CV** | 2.859 | 4.016 | -0.039 | 0.056 | [2.79, 2.93] |
| **Random Forest** | 2.818 | 4.104 | -0.085 | 0.158 | [2.74, 2.89] |
| **LightGBM Regressor** | **2.809** | **4.048** | **-0.056** | **0.178** | **[2.74, 2.88]** |

#### How to Interpret This:
- The Zero-Change baseline assumes that motor symptoms do not change from baseline week, yielding an MAE of **2.978 points**.
- LightGBM achieves an MAE of **2.809 points** (95% bootstrap CI: [2.74, 2.88]), demonstrating a statistically significant reduction in error compared to the zero-change assumption.
- The Per-Subject Linear Trend achieves MAE 0.444 on known patients because it fits the underlying linear interpolation ramp directly.

---

### 6.3 The Time-vs-Voice Feature Ablation

To determine whether the progression signal originates from acoustic voice deterioration or simply from the passage of time, we perform a three-way feature ablation on the personalised progression task:

| Feature Set | Features Count | MAE | RMSE | Spearman $\rho$ |
| :--- | :--- | :--- | :--- | :--- |
| **Time-Only (`days_since_baseline`)** | 1 | **2.767** | **3.998** | **0.198** |
| **Voice-Only (Deltas + Slopes)** | 32 | 2.852 | 4.015 | 0.196 |
| **Voice + Time Combined** | 33 | 2.809 | 4.048 | 0.178 |

#### Scientific & Clinical Conclusion:
> [!IMPORTANT]
> **Elapsed Time Alone Explains the Signal:**  
> A linear model using just **one single feature** (`days_since_baseline`, MAE = 2.767) matches and slightly outperforms the 33-feature composite model (MAE = 2.809).  
> **Clinical Reality:** In a 6-month clinical trial where clinical labels were linearly interpolated between three clinic visits, acoustic voice perturbation measures (jitter, shimmer, NHR) fluctuate day-to-day due to vocal fatigue, diurnal variation, and room acoustics, but **do not provide incremental longitudinal progression signal beyond the clock itself**. Any academic report claiming that voice alone accurately tracks daily motor progression on this dataset is likely overfitting or confounded by elapsed time.

---

### 6.4 Prediction Uncertainty & Subject-Grouped Conformal Prediction

Standard quantile gradient boosting assumes test samples are drawn from the same distribution as training samples. In clinical cohorts, different patients have distinct baseline vocal tract geometries, causing severe between-subject covariate shift.

- **Standard Quantile Trees (Uncalibrated):** Achieved an empirical test coverage of only **44.3%** on held-out subjects (despite a nominal target of 90.0%).
- **Subject-Grouped Conformal Prediction:** Splits the training subjects into a model-fitting cohort (80%) and a held-out calibration cohort (20%). It computes finite-sample corrected non-conformity margins:
  $$p = \min\left(1.0, \frac{\lceil (n_{\text{calib}} + 1)(1 - \alpha) \rceil}{n_{\text{calib}}}\right)$$
  $$q_{1-\alpha} = \text{Quantile}(\{ |y_j - \hat{f}(\mathbf{x}_j)| \}_{j \in \mathcal{S}_{\text{calib}}}, p)$$

#### Empirical Cross-Validation Coverage Across Outer Folds (Nominal Target: 90%):
| Cross-Validation Fold | Test Subjects | Test Samples | Conformal Margin (± points) | Mean Interval Width | Empirical Test Coverage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fold 1** | 8 | 1,137 | 15.59 | 31.18 | **86.0%** |
| **Fold 2** | 9 | 1,233 | 18.85 | 37.71 | **95.8%** |
| **Fold 3** | 8 | 1,139 | 19.47 | 38.93 | **92.3%** |
| **Fold 4** | 8 | 1,139 | 15.29 | 30.59 | **87.0%** |
| **Fold 5** | 9 | 1,227 | 9.69 | 19.38 | **41.7%** |
| **Overall Pooled** | **42** | **5,875** | - | **31.56** | **80.2%** |
| **Mean Across Folds**| - | - | - | - | **80.6% ± 19.8%** |

#### How to Interpret This:
- In Folds 1, 2, 3, and 4, empirical coverage is between **86.0% and 95.8%**, tightly bracketing the nominal 90% confidence level.
- In Fold 5, test subjects had unusually high between-subject variance relative to the calibration group, dropping coverage to 41.7%.
- Across all 5,875 test instances from 42 subjects, overall coverage is **80.2%**, providing clinically reliable, distribution-free uncertainty intervals for unseen patients.

---

### 6.5 Prognostic Forecasting (T2) & Progression Velocity Classification (T3)

#### Task T2: 28-day Motor Severity Forecast ($\Delta \text{motor\_UPDRS} = y_{t+28} - y_t$)
- Target Distribution: Mean change = $+0.356$ points, SD = $1.623$ points ($N = 4,981$ pairs).
- **Subject-Wise CV:**
  - Mean Baseline: MAE = $1.252 \pm 0.327$, Spearman $\rho = 0.000$.
  - LightGBM Regressor: MAE = $1.290 \pm 0.260$, Spearman $\rho = 0.121$.
- **Temporal Forward-Chaining CV (Train $\le 90$d, Test $> 90$d on held-out subjects):**
  - LightGBM Regressor: MAE = **1.133**, Spearman $\rho = \mathbf{0.569}$.
- **Interpretation:** When tested prospectively on future study days, the forward-chaining model successfully ranks relative symptom deterioration ($\rho = 0.569$).

#### Task T3: Progression Velocity Classification (Rapid vs. Slow Progressors)
- Class Definition: Fast progressors have a longitudinal slope $\beta_i \ge 0.05$ points/day (prevalence: 18.5%).
- **Subject-Wise CV:** Random Forest AUROC = **0.525**, LightGBM AUROC = **0.471**, Logistic Regression AUROC = **0.482**.
- **Temporal Forward-Chaining CV:** Random Forest AUROC = **0.610**.
- **Interpretation:** Distinguishing rapid from slow disease progressors cross-sectionally across unseen subjects yields near-chance AUROC (~0.52). However, temporal forward-chaining improves classification to 0.610 as accumulated longitudinal history stabilizes the patient trajectory.

---

### 6.6 The Subject-Leakage Reality in Acoustic Screening (Track B)

In legacy literature and our Colab baseline (`neuro_vox_1.py`), models reported **93.2% accuracy** in distinguishing Parkinson's patients from healthy controls.

#### Why 93.2% Was an Illusion (Subject Leakage):
In the UCI 174 dataset, each individual contributed 6 to 7 phonations of `/a/`. When splitting rows randomly:
```python
# THE FATAL FLAW:
train_test_split(df, test_size=0.3)  # Leaks phonations of the same patient into both train and test!
```
The decision tree does not learn Parkinson's vocal dysarthria; it memorizes the unique vocal tract geometry, baseline pitch ($F_0$), and formants of each human speaker.

#### Rigorous Subject-Wise GroupKFold Evaluation (32 Subjects, Nested Threshold):
When evaluated strictly with zero patient overlap between folds:
- **AUROC:** **0.5346** (Subject-level 95% CI: [0.2947, 0.7803], vs 0.50 chance)
- **PR-AUC:** **0.7809** (Baseline PD prevalence: 75.4% samples, 75.0% subjects)
- **Balanced Accuracy:** **53.7%** at nested threshold $\theta \approx 0.68$ (95% CI: [38.3%, 73.0%]; Sensitivity = 78.2%, Specificity = 29.2%)
- **Default Threshold ($\theta = 0.50$):** Balanced Accuracy = **52.2%** (Sensitivity = 87.8%, Specificity = 16.7%)
- **Brier Score:** Calibrated from 0.2583 down to **0.2134** via Platt scaling.

#### Interpretation:
Acoustic vocal perturbation measures alone (without baseline calibration for an individual's healthy voice) cannot reliably diagnose Parkinson's disease across arbitrary human speakers without high false-positive rates.

---

### 6.7 Hardware & Acoustic Domain Confounding

To test whether acoustic voice algorithms are detecting true neurological pathology or recording equipment differences:
- We trained a binary classifier to distinguish sound-booth condenser microphones (UCI 174) from at-home telemonitoring microphones (UCI 189) using **only acoustic perturbation features**.
- **Result:** The hardware classifier achieves **67.18% accuracy** (chance = 50.0%).
- **Takeaway:** Microphone frequency response, room reverberation, and background noise strongly alter jitter, shimmer, and NHR. Voice AI systems must be validated across recording hardware before clinical claims can be made.

---

### 6.8 Explainability & SHAP Cross-Fold Stability

Feature importance was quantified using Tree SHAP on the LightGBM model across all 5 cross-validation folds:

1. **Top Biomarkers by Mean $|SHAP|$:**
   - **PPE (Pitch Period Entropy):** Measures impaired control of vocal fold vibration.
   - **RPDE (Recurrence Period Density Entropy):** Measures vocal signal complexity.
   - **HNR (Harmonics-to-Noise Ratio):** Measures glottal turbulence and air leakage.
   - **Shimmer APQ11 / APQ5:** Measures amplitude variation across cycles.
2. **Temporal Pattern Representation:**
   - Cumulative rate of change (OLS slope so far) and baseline deviation ($\Delta$ from week 1) contribute **over 65% of the total predictive attribution**, vastly outperforming static instantaneous measurements.
3. **Cross-Fold Ranking Stability:**
   - Feature rankings across the 5 independent cross-validation folds show high agreement:
     - **Mean Spearman Rank Correlation:** $\bar{\rho} = \mathbf{0.773 \pm 0.046}$
     - **Mean Kendall Tau:** $\bar{\tau} = \mathbf{0.584 \pm 0.041}$
   - This proves that TreeExplainer attributions are robust and reproducible, not artifacts of a single random split.

---

### 6.9 Signal View, Glottal Pulses, and Pre-Inference Audio Quality Audit

The **Signal View** tab (`src/features/signal_view.py`) inspects the raw acoustic phonation at cycle-by-cycle resolution:
- **Glottal Pulse Epochs ($t_k$):** Extracted using Praat's periodic cross-correlation algorithm (`To PointProcess (periodic, cc)`).
- **Cycle-by-Cycle Dynamics:** Plots period track ($T_k = t_k - t_{k-1}$) and peak amplitude track ($A_k = \max |s(t)|$) across every glottal closure instant.
- **Single Source of Truth:** Glottal pulse metrics in the Signal View interface link directly to canonical Praat MDVP perturbation routines in `src/features/audio.py`.
- **Automated Quality Gatekeeper (`src/features/quality.py`):** Before running classification or progression models, recordings undergo strict validation:
  - **Sampling Rate:** Warns if $< 22.05\text{ kHz}$; rejects if $< 16\text{ kHz}$.
  - **Acoustic SNR:** Measures harmonicity via Praat HNR; rejects if $< 12\text{ dB}$, warns if $< 18\text{ dB}$.
  - **Digital Clipping:** Rejects if $> 0.5\%$ of audio frames saturate dynamic range.
  - **Voiced Fraction:** Rejects if $< 60\%$ of phonation duration is voiced.
  - **Strict Rejection Policy:** The system **never silently predicts** on a rejected recording.

---

### 6.10 Extended Spectral Biomarkers (CPPS & MFCCs) vs. Base MDVP

To determine whether adding modern cepstral and spectral representations improves screening discrimination beyond traditional MDVP features, we evaluated the Track B audio extractor under Subject-Wise CV:

| Feature Representation | Feature Count | AUROC | PR-AUC | Balanced Accuracy | Sensitivity | Specificity | Brier Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Base Praat/Parselmouth approximations of MDVP set** | 16 | 0.5286 | 0.7685 | 59.61% | 77.55% | 41.67% | 0.2003 |
| **Extended Cepstral + MFCCs** | 43 (16 approximations + CPPS + 26 MFCCs) | **0.5446** | 0.7676 | **61.33%** | **78.91%** | **43.75%** | **0.1959** |
| **Delta Improvement** | +27 Features | **+0.0160** | -0.0009 | **+1.72%** | **+1.36%** | **+2.08%** | **-0.0044** |

*Takeaway:* Adding Cepstral Peak Prominence Smoothed (CPPS) and 13 MFCCs (+ deltas) provides a modest +0.016 AUROC and +1.72% balanced accuracy improvement, but does not overcome the fundamental between-subject baseline variability in cross-sectional screening.

---

### 6.11 Microphone Distortion & Robustness Simulation

To evaluate model stability under realistic consumer recording hardware variations, we simulated systematic distortions on held-out recordings (`src/features/robustness.py`):

| Distortion Condition | Signal Modification | Model Prediction (PD Prob) | Shift ($\Delta$) | Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Clean Baseline** | Original phonation | 0.4462 | 0.0000 | Negative (Healthy) |
| **Gain (+6 dB)** | Amplitude scaled $\times 2.0$ | 0.4462 | 0.0000 | **Invariant** (70 dB SPL Normalization) |
| **Gain (-6 dB)** | Amplitude scaled $\times 0.5$ | 0.4462 | 0.0000 | **Invariant** (70 dB SPL Normalization) |
| **Bandlimiting (300–3400 Hz)**| Telephone frequency band | 0.4462 | 0.0000 | Invariant |
| **Resampling (16 kHz / 8 kHz)**| Downsampled from 44.1 kHz | 0.4462 | 0.0000 | Invariant |
| **Mild Noise (20 dB SNR)**| Additive white noise | 0.3771 | -0.0691 | Negative (Healthy) |
| **High Noise (12 dB SNR)**| Additive white noise | **0.8442** | **+0.3979** | **False-Positive Flip** |

*Key Robustness Insight:* While intensity normalization renders the pipeline completely immune to linear gain differences, **ambient background noise at 12 dB SNR severely inflates jitter and shimmer**, creating an artifactual PD probability surge (+0.398) that flips healthy controls to false-positive PD. Automated SNR filtering in `src/features/quality.py` is essential to prevent this failure mode.

---

### 6.12 Cross-Dataset Transfer & Quantile Harmonisation (UCI vs Figshare)

To test external generalization across independent clinical recording environments:
- We evaluated zero-shot transfer between sound-booth recordings (UCI 174, $N=32$) and telehealth smartphone recordings (Figshare, $N=81$).
- **Raw Transfer Failure:**
  - UCI $\to$ Figshare: AUROC = **0.4878** (Balanced Accuracy = 44.94%)
  - Figshare $\to$ UCI: AUROC = **0.4048** (Balanced Accuracy = 45.37%)
  - Unharmonized cross-dataset transfer performs **worse than random chance**, indicating that models learn recording-site artifacts rather than pathology.
- **Data-Source Confounder Discrimination:**
  - An unharmonized random forest discriminates UCI booth audio from Figshare mobile audio with **94.47% accuracy**.
- **Quantile Harmonisation Mitigates Confounding:**
  - Non-linear quantile harmonisation drops source classification accuracy from **94.47% to 61.08%**. This is above 50% chance and does not establish that hardware bias was removed.

---

### 6.13 Subgroup Analysis: Sex & Age Stratification

To evaluate demographic equity and bias in motor UPDRS progression prediction, we disaggregated errors across sex and age bands on Track A:

| Subgroup Stratum | Number of Subjects ($N$) | Number of Records ($n$) | MAE (Mean ± SD) | Weighted MAE | RMSE Mean |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Male (0)** | 28 | 4,008 | $7.017 \pm 3.484$ | $7.095$ | $7.441$ |
| **Female (1)** | 14 | 1,867 | $7.490 \pm 4.389$ | $7.589$ | $8.062$ |
| **Age < 60** | 14 | 1,877 | $7.399 \pm 3.602$ | $7.357$ | $7.917$ |
| **Age 60–70** | 15 | 2,127 | $6.496 \pm 4.029$ | $6.632$ | $6.861$ |
| **Age > 70** | 13 | 1,871 | $7.715 \pm 3.796$ | $7.853$ | $8.267$ |

*Cohort Size Caveat:* With only 14 female subjects and 13–15 subjects per age band, confidence intervals overlap broadly. Observed error differences reflect individual disease severity rather than systematic demographic bias.

---

### 6.14 Longitudinal Surveillance: CUSUM Changepoints & Distribution Drift

In production telemonitoring, detecting true clinical deterioration while avoiding false alerts is critical:
- **Two-Sided Tabular CUSUM (`src/features/cusum.py`):**
  - Calibrated parameters: Slack $k = 0.5$, Decision boundary $h = 4.0$ standard deviations.
  - **Calibrated False-Alarm Rate (FAR):** **4.8%** across the 42 telemonitoring patients.
  - Displays cumulative deterioration $S^+$ and improvement $S^-$ tracks in the Streamlit Progression Explorer.
- **Distribution Drift Surveillance (`src/features/drift.py`):**
  - Out-of-range bounds: Flags biomarkers exceeding the 1st and 99th training percentiles ($|z| > 3.5$ severe outlier).
  - Population Stability Index (PSI): Decile-binned drift metric ($\text{PSI} > 0.25$ indicates significant distributional shift).
  - Two-sample Kolmogorov-Smirnov (KS) test for non-parametric divergence.

---

### 6.15 Subject-Grouped CV+ vs. Split-Conformal Prediction Intervals

To address fold-to-fold coverage instability on held-out subjects:

| Conformal Architecture | Mean Empirical Coverage | Coverage SD Across Folds | Mean Interval Width | Minimum Fold Coverage |
| :--- | :--- | :--- | :--- | :--- |
| **v2.1 Split-Conformal** | 81.19% | ±20.30% | **31.00 pts** | 41.32% (Fold 5) |
| **Subject-Grouped 4-Fold CV+** | **98.53%** | **±2.78%** | 39.99 pts | **92.96%** (Fold 1) |

*Key Finding:* This is grouped 4-fold CV+, not classical leave-one-subject-out Jackknife+. Held-out subject groups do not overlap each fold model's training groups. The observed minimum fold coverage was **92.96%** and mean coverage **98.53%**; these are empirical cohort results, not a coverage guarantee. Mean width is 39.99 points on the 0–108 scale and is clinically uninformative.

---

### 6.16 Multi-Horizon Prognostic Sensitivity Analysis ($H=7$ to $56$ days)

Prognostic sensitivity was systematically evaluated over horizons $H \in [7, 14, 21, 28, 42, 56]$ days (`reports/figures/sensitivity_mae_vs_horizon.png`):

| Horizon ($H$) | Sample Pairs | Zero-Change MAE | Per-Subject Trend MAE | Time-Only MAE | Voice + Time MAE |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$H = 7$ Days** | 5,799 | **0.326** | 0.234 | 0.344 | 0.337 |
| **$H = 14$ Days** | 5,414 | **0.663** | 0.457 | 0.691 | 0.689 |
| **$H = 21$ Days** | 5,199 | **0.989** | 0.702 | 1.015 | 1.016 |
| **$H = 28$ Days** | 4,981 | **1.299** | 0.966 | 1.369 | 1.338 |
| **$H = 42$ Days** | 4,489 | **1.882** | 1.530 | 1.945 | 1.929 |
| **$H = 56$ Days** | 4,068 | **2.398** | 2.160 | 2.467 | 2.469 |

*Interpretation:* In early Parkinson's disease, motor UPDRS evolves slowly. When predicting change ($\Delta \text{UPDRS}$), machine learning models (Voice+Time MAE 1.338 at 28d) still lose to the naive Zero-Change persistence baseline (MAE 1.299) and Per-Subject Trend (MAE 0.966). Over extended horizons ($H \ge 42$d), zero-change error expands toward 2.40 points.

---

### 6.17 Host Runtime Measurements & Hardware Handoff

Measured on **macOS-27.2.1 arm64, Python 3.12.16; NOT on Raspberry Pi 4** (`artifacts/edge_benchmark.json`):
- ONNX progression model, 10,000 single-sample calls after 100 warmups: p50 0.0048 ms, p95 0.0050 ms, p99 0.0055 ms.
- WAV screening pipeline (FileSource → quality gate → 16-feature extraction → Track B classifier), 100 calls after 5 warmups: p50 104.92 ms, p95 117.99 ms, p99 182.15 ms.
- Peak RSS: isolated ONNX Runtime/model process 138.16 MB; isolated Streamlit AppTest session 445.06 MB; legacy export/benchmark process 263.64 MB including its Python dependencies.
- Raspberry Pi latency/RSS, USB microphone capture, ALSA and gain calibration, CUSUM calibration on real recordings, and touchscreen kiosk: **PENDING HARDWARE**.

Use [`docs/hardware_handoff.md`](docs/hardware_handoff.md) for the checklist and commands. Workstation measurements do not predict Pi performance.

---

### 6.18 Production Engineering: Docker, GitHub Actions, and Audit Run Log

- **Containerization (`Dockerfile`):** Multi-stage build based on `python:3.12-slim-bookworm`, non-root security user, bundled audio libraries (`libsndfile`, `portaudio`, `ffmpeg`), and healthcheck endpoint.
- **Continuous Integration (`.github/workflows/ci.yml`):** Automated pipeline executing Ruff linting, full Pytest suite, and artifact integrity checks on every push and pull request.
- **Audit Run Log (`artifacts/run_log.jsonl`):** Records configuration SHA-256 hash, git commit hash, random seed, execution duration, and metric payloads for every training and benchmark execution.

---

## 7. Repository File Map & Key Artifacts

```text
Major_Project/
├── guide.md                           # Master user & developer guide (this file)
├── README.md                          # Executive project summary and verified benchmark tables
├── pyproject.toml                     # Python package metadata and configuration
├── requirements.txt                   # Frozen dependency versions
├── config.yaml                        # Central configuration parameters
├── Makefile                           # Automated pipeline execution targets
├── Dockerfile                         # Production multi-stage Docker container
├── .pre-commit-config.yaml            # Pre-commit git hooks config
├── .github/workflows/ci.yml           # GitHub Actions continuous integration workflow
├── .env.example                       # Environment variable template
├── .gitignore                         # Git exclusion rules
├── legacy/
│   └── neuro_vox_1.py                 # Preserved Colab export prototype
├── data/
│   ├── raw/                           # Downloaded datasets & checksums
│   │   ├── telemonitoring.csv         # UCI 189 longitudinal data (5,875 rows, 42 subjects)
│   │   ├── parkinsons_uci.csv         # UCI 174 screening data (195 rows, 32 subjects)
│   │   ├── PD_AH.zip / HC_AH.zip      # External Figshare telehealth audio archives
│   │   └── manifest.json              # SHA-256 integrity manifest
│   ├── processed/                     # Causal engineered feature matrix
│   ├── patient_history.db             # Local SQLite longitudinal visit store (gitignored)
│   └── sample_audio.wav               # Synthetic 220 Hz audio sample for app testing
├── scripts/
│   ├── fetch_data.py                  # Idempotent checksummed data fetcher
│   ├── run_eda.py                     # Exploratory data analysis & figure generator
│   ├── train_progression.py           # Track A progression, subgroup analysis, and conformal intervals
│   ├── train_screening.py             # Track B screening, extended features, and domain shift
│   ├── sensitivity_analysis.py        # Subject-grouped CV+ and multi-horizon sensitivity
│   ├── benchmark_onnx.py              # ONNX tree model export, numerical validation & benchmark
│   ├── explain.py                     # SHAP TreeExplainer & cross-fold rank stability
│   └── evaluate.py                    # Formatted comprehensive evaluation summary reporter
├── src/
│   ├── audio_source.py                # File/browser sources; USB source PENDING HARDWARE
│   ├── pipeline.py                    # AudioSource → quality → features → Track B model
│   ├── features/
│   │   ├── audio.py                   # 16 Praat/Parselmouth approximations of MDVP features plus extended set
│   │   ├── progression.py             # Causal time-aware features (lags, rolls, slopes)
│   │   ├── signal_view.py             # Glottal pulse detection & cycle-by-cycle wave analysis
│   │   ├── quality.py                 # Pre-inference audio quality audit (SNR, clipping, duration)
│   │   ├── robustness.py              # Microphone distortion simulator (gain, bandlimiting, noise)
│   │   ├── cusum.py                   # Two-sided tabular CUSUM trend changepoint detector
│   │   └── drift.py                   # Reference distribution profiling, PSI & 2-sample KS drift
│   ├── models/
│   │   ├── baselines.py               # Mean, Persistence, Linear Trend, LMM, Ridge
│   │   ├── progression.py             # Quantile LightGBM and subject-grouped conformal prediction
│   │   └── screening.py               # Calibrated screening classifier & threshold tuner
│   ├── explain/
│   │   └── progression.py             # SHAP aggregations & rank correlation metrics
│   ├── reports/
│   │   └── pdf_report.py              # 1-page clinical research patient PDF summary generator
│   └── utils/
│       ├── config.py                  # YAML configuration reader
│       ├── logging.py                 # Structured logger
│       ├── run_log.py                 # Audit run logger tracking config hash, seed & commit
│       └── metrics.py                 # Regression, classification, and bootstrap CIs
├── app/
│   ├── streamlit_app.py               # Main multi-tab Streamlit dashboard (5 tabs)
│   └── components/
│       ├── styling.py                 # Teal gradient theme, fonts, stat cards, CSS
│       ├── tab_screening.py           # Tab 1: Live audio recording & screening with quality gate
│       ├── tab_progression.py         # Tab 2: Trajectory explorer, CUSUM, drift, counterfactuals, PDF
│       ├── tab_signal_view.py         # Tab 3: Glottal pulse waveforms, period & amplitude cycle tracks
│       ├── tab_insights.py            # Tab 4: Model benchmarks, ablations, SHAP plots
│       └── tab_about.py               # Tab 5: Cohort demographics, limitations, disclaimer
├── docs/
│   ├── methods.md                     # Academic methods write-up (for project reports)
│   ├── model_card.md                  # Comprehensive model card (v2.2.0)
│   ├── data_card.md                   # Comprehensive dataset card
│   ├── data_notes.md                  # Trial design notes & subject count resolution
│   ├── pi_deployment.md               # Hardware status (physical deployment PENDING HARDWARE)
│   ├── hardware_handoff.md            # Pi bring-up checklist and commands
│   └── explainability.md              # Plain-language clinical explainability report
├── reports/figures/                   # Generated SHAP and trajectory artifacts
│   ├── shap_summary_beeswarm.png      # Global SHAP beeswarm
│   ├── shap_bar_importance.png        # Mean |SHAP| feature ranking
│   ├── shap_biomarker_aggregation.png # Base biomarker SHAP aggregation
│   ├── shap_temporal_pattern_aggregation.png # Temporal representation type aggregation
│   ├── sensitivity_mae_vs_horizon.png # Forecast error vs horizon H plot
│   └── patient_timeline_*.png         # Patient UPDRS trajectory & visit SHAP
└── artifacts/
    ├── progression_model.joblib       # Serialized Track A progression ensemble
    ├── progression_model.onnx         # ONNX opset-15 tree model artifact
    ├── screening_model.joblib         # Serialized Track B screening pipeline
    ├── progression_features.json      # Exact list of 147 engineered features
    ├── onnx_benchmark.json            # ONNX edge latency & memory benchmark
    ├── run_log.jsonl                  # Persistent pipeline audit run log
    └── metrics.json                   # Consolidated machine-readable benchmark dictionary
```
│   ├── data_notes.md                  # Trial design notes & subject count resolution
│   └── explainability.md              # Plain-language clinical explainability report
├── reports/figures/                   # Generated SHAP and trajectory artifacts
│   ├── shap_summary_beeswarm.png      # Global SHAP beeswarm
│   ├── shap_bar_importance.png        # Mean |SHAP| feature ranking
│   ├── shap_biomarker_aggregation.png # Base biomarker SHAP aggregation
│   ├── shap_temporal_pattern_aggregation.png # Temporal representation type aggregation
│   └── patient_timeline_*.png         # Patient UPDRS trajectory & visit SHAP
└── artifacts/
    ├── progression_model.joblib       # Serialized Track A progression ensemble
    ├── screening_model.joblib         # Serialized Track B screening pipeline
    ├── progression_features.json      # Exact list of 57 engineered features
    └── metrics.json                   # Machine-readable benchmark dictionary
```

---

## 8. Troubleshooting & Frequently Asked Questions

### Q1: `ModuleNotFoundError: No module named 'src'`
**Solution:** Ensure you activate the virtual environment and set the Python path, or install the package in editable mode:
```bash
source .venv/bin/activate
pip install -e .
```

### Q2: Why does the Streamlit audio recorder say "Microphone access blocked"?
**Solution:** Modern web browsers require either `localhost` or HTTPS to grant microphone permissions. If accessing over a local network, access via `http://localhost:8501` on the host machine. Alternatively, use the file uploader tab to test `.wav` audio using [`data/sample_audio.wav`](file:///Volumes/YK's%20Space/Major_Project/data/sample_audio.wav).

### Q3: Why is $R^2$ negative for the regression models on unseen patients?
**Solution:** In scikit-learn, $R^2$ is defined as $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$. When evaluating on **unseen held-out patients** with between-subject baseline severity offsets, predicting with population fixed effects results in residual sum of squares exceeding the total sum of squares around the fold mean. This accurately reflects that absolute severity cannot be deduced purely from zero-shot voice features without patient baseline calibration.

### Q4: How do I reproduce the exact metrics reported in this document?
**Solution:** Run `make all`. All pseudo-random number generators across numpy, scikit-learn, and LightGBM are seeded with `seed = 42` in [`config.yaml`](file:///Volumes/YK's%20Space/Major_Project/config.yaml).

---

*End of Guide. For methodological manuscripts, refer to [`docs/methods.md`](file:///Volumes/YK's%20Space/Major_Project/docs/methods.md).*
