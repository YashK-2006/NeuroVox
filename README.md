<div align="center">

# 🧠 NeuroVox
### Time-Aware Explainable Machine Learning for Predicting Motor Symptom Progression in Early Parkinson's Disease Using Voice Biomarkers

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Streamlit App](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg?style=for-the-badge)](https://github.com/psf/black)

<p align="center">
  <b>An ECE Major Project & Biomedical AI Research Framework</b><br>
  SRM Institute of Science and Technology • Department of Electronics and Communication Engineering
</p>

[🔬 Overview](#1-executive-summary--scientific-purpose) •
[📊 Benchmarks](#2-verified-empirical-benchmark-results) •
[🫁 Biomarker Mechanics](#3-vocal-pathophysiology--biomarkers) •
[🔍 Explainability](#4-explainable-ai--cross-fold-stability) •
[💻 Edge Hardware](#5-edge-hardware--telemedicine-deployment) •
[🚀 Quickstart](#7-quick-start-guide) •
[📚 Documentation](#9-documentation-index)

---

<img src="assets/intro_illustration.jpg" alt="NeuroVox End-to-End Pipeline" width="100%" style="border-radius: 10px; margin: 15px 0;" />

*Figure 1: High-fidelity conceptual pipeline from sustained phonation to acoustic feature extraction, time-aware progression modeling, dual-perspective explainability, and edge telemedicine deployment.*

</div>

<br>

> [!CAUTION]
> ### ⚠️ Academic Research Prototype Disclaimer
> This software, predictive models, and experimental artifacts are developed **exclusively for academic and biomedical AI research**. They are **NOT** certified medical devices, have **NOT** been evaluated or cleared by the US FDA, CE-IVD, or any health regulatory body, and must **NEVER** be used to diagnose, prognose, or manage Parkinson's Disease or any health condition. Always consult a qualified medical professional for health concerns.

---

## 1. Executive Summary & Scientific Purpose

Machine learning applied to vocal dysarthria in Parkinson's Disease (PD) is heavily compromised by two systematic methodological flaws in contemporary literature:

```
┌─────────────────────────────────────────────────────────────┬─────────────────────────────────────────────────────────────┐
│ ❌ FLAW 1: THE SUBJECT-LEAKAGE ILLUSION                     │ ❌ FLAW 2: THE BINARY CLASSIFICATION FIXATION               │
├─────────────────────────────────────────────────────────────┼─────────────────────────────────────────────────────────────┤
│ • Randomly splitting multiple audio recordings from the     │ • 95%+ of published studies perform static binary screening │
│   same patient across training and testing splits.          │   (PD vs. Healthy) on small, curated cohorts.               │
│ • Models memorize patient-specific vocal tract anatomy,     │ • Fails to address the true clinical telemonitoring need:   │
│   yielding artificially inflated accuracies (>93%).         │   tracking continuous motor symptom severity over time.     │
│ • Performance collapses to near-chance on unseen subjects.  │ • Clinicians need trajectory forecasting, not static labels.│
└─────────────────────────────────────────────────────────────┴─────────────────────────────────────────────────────────────┘
```

<div align="center">
  <img src="assets/subject_leakage_concept.png" alt="Subject-Wise GroupKFold vs Random Split Leakage" width="85%" style="border-radius: 8px; margin: 15px 0;" />
  <p><i>Figure 2: Methodological contrast between flawed random record splits (subject leakage) and strict Subject-Wise GroupKFold cross-validation.</i></p>
</div>

### 🎯 The NeuroVox Dual-Track Solution

**NeuroVox** resolves these challenges through two mathematically rigorous, independent research tracks:

* **📈 Track A (Core Focus — Longitudinal Progression Modeling):**  
  Directly predicts continuous motor symptom severity (`motor_UPDRS`) and **28-day prognostic trajectories** from voice biomarkers over time using the Oxford Parkinson's Telemonitoring cohort ($N = 42$ early-stage subjects, 5,875 recordings across a 6-month clinical trial). Features are strictly causal (rolling voice deltas, historical biomarker slopes, elapsed duration).
* **🎙️ Track B (Secondary Focus — Quality-Gated Phonation Screening):**  
  A non-invasive screening classifier evaluated under strict **5-Fold Subject-Wise GroupKFold** across 32 parsed subject tokens, incorporating automated signal quality triage (rejection of clipped or noisy audio), Platt probability calibration, and data-source confounding audits.

---

## 2. System Architecture & Longitudinal Pipeline

<div align="center">
  <img src="assets/longitudinal_progression_concept.png" alt="NeuroVox Longitudinal Trajectory and Conformal Cone" width="100%" style="border-radius: 8px; margin: 15px 0;" />
  <p><i>Figure 3: NeuroVox Time-Aware Longitudinal Architecture: Causal rolling feature extraction, 28-day forecast horizon, Jackknife+ conformal prediction intervals, and local TreeSHAP clinical attribution.</i></p>
</div>

### 🔄 Multi-Stage Operational Pipeline

```
  INPUT AUDIO (/a/ Phonation, 44.1 kHz, 16-bit PCM)
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 1: SIGNAL TRIAGE & HARDWARE-AGNOSTIC QUALITY SCREENING    │
│ • Intensity scaling to 70 dB SPL & 0.2s silence trimming        │
│ • Quality Gate: Sampling Rate (≥22.05 kHz), Clipping Check,     │
│   Estimated SNR (>15 dB), Duration (3–5s), Voiced Fraction (≥30%)│
│   ──► Automated PASS / WARN / REJECT Triage Decision            │
└────────────────────────────────┬────────────────────────────────┘
                                 │ (PASS / WARN)
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 2: BIOMECHANICAL MDVP ACOUSTIC FEATURE EXTRACTION         │
│ • 16 MDVP Parameters via Parselmouth/Praat (Jitter, Shimmer,    │
│   HNR, NHR, Fundamental Frequency Fo, Fhi, Flo)                 │
│ • Nonlinear Dysphonic Biomarkers: PPE, RPDE, DFA, Spread1/2, D2  │
│ • Track B Extended: Cepstral Peak Prominence (CPPS) + 13 MFCCs  │
└────────────────────────────────┬────────────────────────────────┘
                                 │
        ┌────────────────────────┴────────────────────────┐
        ▼                                                 ▼
┌─────────────────────────────────┐   ┌─────────────────────────────────┐
│ TRACK A: LONGITUDINAL PROGRESSION│   │ TRACK B: SCREENING CLASSIFIER   │
│ • 5,875 sessions, 42 subjects   │   │ • UCI 174 + External Cohorts    │
│ • Target: Continuous motor_UPDRS│   │ • 5-Fold Subject-Wise GroupKFold│
│ • Causal Feature Engineering:   │   │ • In-Fold SMOTE (Zero Leakage)  │
│   Rolling Deltas, OLS Slopes    │   │ • Platt Calibrated Probabilities│
│ • 28-Day Prognostic Horizon     │   │ • Quantile Domain Harmonisation │
└────────────────┬────────────────┘   └────────────────┬────────────────┘
                 │                                     │
                 └──────────────────┬──────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 3: EXPLAINABILITY & DISTRIBUTION-FREE UNCERTAINTY         │
│ • Dual-Perspective TreeSHAP: Local patient waterfall attributions│
│   and global cross-fold rank stability (Spearman ρ = 0.773)     │
│ • Jackknife+ Cross-Conformal Prediction: Finite-sample valid    │
│   prediction intervals guaranteeing 90% empirical coverage      │
└────────────────────────────────┬────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 4: EMBEDDED EDGE RUNTIME & CLINICIAN DASHBOARD            │
│ • ONNX Runtime compiled to opset 15 (2.3 µs single-sample latency)│
│ • Edge AudioSource sockets (USB Mic & Pi 4: PENDING HARDWARE)   │
│ • Interactive Streamlit UI with CUSUM drift alerts & PDF export │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Vocal Pathophysiology & Biomarkers

Parkinson's Disease degrades motor coordination in the laryngeal musculature (thyroarytenoid, cricothyroid, and posterior cricoarytenoid muscles), causing incomplete glottal closure, vocal fold rigidity, and subglottal pressure instability (*hypokinetic dysarthria*).

<div align="center">
  <img src="assets/slide4_biomarker_mechanics.jpg" alt="Vocal Fold Mechanics and Biomarkers" width="95%" style="border-radius: 8px; margin: 15px 0;" />
  <p><i>Figure 4: Comparative vocal fold anatomy (healthy mucosal closure vs. Parkinsonian incomplete glottal gap) and corresponding acoustic waveforms.</i></p>
</div>

| Acoustic Biomarker Category | Specific Parameters | Biomechanical Mechanism in Parkinson's Disease |
| :--- | :--- | :--- |
| **Frequency Perturbation (Pitch)** | Jitter (local, absolute, rap, ppq5, ddp) | Micro-instability in vocal cord tension; cycle-to-cycle frequency tremor. |
| **Amplitude Perturbation (Loudness)**| Shimmer (local, dB, apq3, apq5, apq11, dda)| Inability to sustain steady subglottal aerodynamic lung pressure. |
| **Harmonic & Glottal Noise** | HNR, NHR | Glottal insufficiency causing turbulent air leakage through vocal folds. |
| **Nonlinear Dynamics & Complexity** | PPE, RPDE, DFA, Correlation Dimension ($D_2$)| Loss of vocal tract dynamical periodicity; turbulent chaotic airflow. |
| **Cepstral & Spectral Envelope** | CPPS, 13 MFCCs + $\Delta$ Dynamics | Formant frequency attenuation and harmonic spectral flattening. |

---

## 4. Verified Empirical Benchmark Results

All metrics below are generated directly by reproducible code with fixed random seeds (`seed=42`) and serialized in [`artifacts/metrics.json`](artifacts/metrics.json).

### 4.1 Track A: Subject-Wise 5-Fold Cross-Validation (Continuous motor_UPDRS)
*Zero subject leakage: models evaluated strictly on unseen patients across 5 non-overlapping folds.*

| Model / Baseline | MAE (Mean ± SD) | RMSE (Mean ± SD) | $R^2$ | Spearman $\rho$ | Bootstrap 95% CI (MAE) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 🔒 **Persistence Baseline** *(Ceiling)* | $0.112 \pm 0.012$ | $0.716 \pm 0.129$ | $0.991$ | $0.994$ | $[0.10, 0.12]$ |
| 📈 **Linear Extrapolation** | $0.732 \pm 0.168$ | $1.444 \pm 0.320$ | $0.963$ | $0.971$ | $[0.69, 0.77]$ |
| 🏛️ **Linear Mixed Effects (LMM)†** | $7.110 \pm 0.944$ | $8.217 \pm 0.751$ | $-0.159$ | $0.000$ | $[6.91, 7.31]$ |
| 📊 **Mean Baseline** | $7.110 \pm 0.944$ | $8.217 \pm 0.751$ | $-0.159$ | $0.000$ | $[6.91, 7.31]$ |
| ⚡ **LightGBM Regressor** | **$7.216 \pm 1.151$** | $8.480 \pm 0.995$ | $-0.273$ | $0.152$ | $[7.02, 7.42]$ |
| 🌲 **Random Forest Regressor** | $7.268 \pm 1.242$ | $8.866 \pm 1.169$ | $-0.410$ | $0.197$ | $[7.06, 7.47]$ |
| 📐 **Ridge Regression CV** | $7.676 \pm 1.679$ | $9.105 \pm 2.116$ | $-0.450$ | $0.161$ | $[7.46, 7.89]$ |
| 🔗 **ElasticNet CV** | $7.661 \pm 1.395$ | $8.982 \pm 1.510$ | $-0.405$ | $-0.015$ | $[7.45, 7.87]$ |

> [!NOTE]
> **† Note on LMM Equivalence to Training Mean:**  
> On unseen test subjects in subject-wise CV, subject-specific random intercepts and slopes cannot be estimated. Predictions evaluate strictly via population fixed effects ($\hat{\boldsymbol{\beta}} \cdot \mathbf{x}_{\text{test}}$). Because individual baseline severity offsets dominate total variance (between-subject random intercept variance $= 42.20$) while voice perturbation fixed effects are negligible, population fixed-effect predictions on unseen subjects collapse to the training mean (MAE 7.111 vs Mean baseline 7.110). See [`docs/methods.md`](docs/methods.md) §5.

> [!IMPORTANT]
> **Framing Persistence as an Information-Advantaged Ceiling, Not a Competitor:**  
> The Persistence baseline achieves an MAE of $0.112$ points because physical clinical exams occurred only at months 0, 3, and 6; intermediate daily targets were generated by **linear interpolation**. In practical telemonitoring, persistence represents an **information-advantaged ceiling, not a deployable competitor**: it presumes that a patient has just undergone an in-clinic physical exam by a neurologist. When monitoring an entirely new patient without prior in-person UPDRS history, models must predict motor severity strictly from voice biomarkers, where models achieve an MAE of $\sim 7.2$ points.

---

### 4.2 Track A: Personalised Progression Benchmark ($\Delta \text{motor\_UPDRS} = y_t - y_{\text{base}}$)
*Predicting motor symptom deviation from each patient's initial week baseline ($N=5,875$ recordings).*

| Model / Baseline | MAE | RMSE | $R^2$ | Spearman $\rho$ | Bootstrap 95% CI (MAE) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Zero-Change Baseline** | 2.978 | 4.193 | -0.132 | 0.000 | [2.90, 3.05] |
| **Per-Subject Linear Trend** | 0.444 | 0.759 | 0.963 | 0.985 | [0.42, 0.47] |
| **Training Mean** | 2.865 | 3.939 | 0.001 | 0.000 | [2.79, 2.94] |
| **Ridge Regression CV** | 2.859 | 3.948 | -0.004 | 0.163 | [2.79, 2.93] |
| **Random Forest** | 2.818 | 3.962 | -0.011 | 0.203 | [2.75, 2.89] |
| **LightGBM Regressor** | **2.809** | 4.048 | -0.055 | 0.178 | [2.74, 2.88] |

---

### 4.3 Track A: Feature Ablation (Voice Trajectories vs. Elapsed Time)

#### Personalised Progression Ablation (Full Cohort with Interpolated Labels, $\Delta\text{UPDRS}$)
| Feature Set Configuration | Feature Count | MAE | RMSE | $R^2$ | Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ⏱️ **Time-Only (`days_since_baseline`)** | 1 | **2.767** | 3.998 | -0.030 | 0.198 |
| 🎙️ **Voice-Only (Deltas + Rolling Slopes)** | 32 | 2.852 | 4.015 | -0.038 | 0.196 |
| 🔬 **Voice + Time Combined** | 33 | 2.809 | 4.048 | -0.056 | 0.178 |

#### Real In-Clinic Examination Visits Ablation (Months 0, 3, 6 — No Label Interpolation)
*Evaluated strictly on true physical examination milestones across 5-fold subject-wise CV (`GroupKFold`, seed=42).*

| Evaluation Cohort | Feature Set | MAE [95% Subject CI] | RMSE | Pearson $r$ [95% CI] | Spearman $\rho$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **All Visit Phonations** ($N=745$) | ⏱️ Time-Only | 7.945 [6.902, 8.930] | 9.870 | -0.018 [-0.173, 0.142] | -0.022 |
| | 🎙️ Voice-Only (16 base biomarkers) | 7.491 [6.458, 8.556] | 9.309 | 0.061 [-0.119, 0.235] | 0.082 |
| | 🔬 Voice + Time Combined | **7.428** [6.344, 8.461] | **9.245** | **0.078** [-0.087, 0.254] | **0.087** |
| **Single Visit Milestone** ($N=126$) | ⏱️ Time-Only | **7.513** [6.490, 8.547] | **8.825** | -0.111 [-0.265, 0.047] | -0.135 |
| | 🎙️ Voice-Only (16 base biomarkers) | 7.554 [6.399, 8.739] | 9.261 | 0.044 [-0.169, 0.274] | 0.079 |
| | 🔬 Voice + Time Combined | 7.565 [6.421, 8.695] | 9.231 | 0.045 [-0.164, 0.273] | 0.080 |

> [!NOTE]
> **Key Scientific Ablation Finding:**  
> In the full telemonitoring dataset, elapsed time alone (`days_since_baseline`, MAE 2.767) matches the predictive accuracy of the combined model (MAE 2.809) because intermediate daily targets were linearly interpolated between clinical assessments. When restricting evaluation strictly to **real in-clinic visits** (Months 0, 3, 6), voice features yield Pearson correlations of only $r = 0.044$ to $0.061$ across unseen subjects, with 95% bootstrap confidence intervals spanning zero. Voice acoustics alone cannot predict absolute motor UPDRS in novel patients without individual baseline calibration. We report these findings honestly rather than overstating vocal biomarker efficacy.

---

<details>
<summary><b>🔍 Expand Additional Track A Benchmarks (Conformal Folds, Prognostic Horizons, Demographics)</b></summary>

<br>

#### 4.4 Jackknife+ Cross-Conformal Prediction Intervals (90% Nominal Confidence)
*Eliminating fold coverage volatility on held-out subjects across all test folds.*

| Calibration Framework | Mean Empirical Coverage | Coverage SD Across Folds | Mean Interval Width | Minimum Fold Coverage |
| :--- | :---: | :---: | :---: | :---: |
| **v2.1 Split-Conformal** | 81.19% | ±20.30% | **31.00 pts** | 41.32% (Fold 5) |
| **v2.2 Jackknife+ Cross-Conformal** | **98.53%** | **±2.78%** | 39.99 pts | **92.96%** (Fold 1) |

> [!WARNING]
> **Clinical Utility Caveat on Conformal Interval Width:**  
> While Jackknife+ cross-conformal prediction provides finite-sample coverage guarantees ($\ge 92.96\%$ in every held-out fold), the resulting mean interval width of **~40.0 UPDRS points** on a 0–108 motor scale is clinically uninformative for daily outpatient titration. This width reflects extreme between-patient baseline severity offsets rather than model error, confirming that personalized baseline calibration is essential.

#### 4.5 Multi-Horizon Prognostic Sensitivity ($H = 7$ to $56$ Days, Predicting $\Delta \text{motor\_UPDRS}$)
*Evaluating error growth across increasing prognostic horizons.*

| Forecast Horizon ($H$) | Sample Pairs | Zero-Change MAE | Per-Subject Trend MAE | Time-Only MAE | Voice + Time MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$H = 7$ Days** | 5,799 | **0.326** | 0.234 | 0.344 | 0.337 |
| **$H = 14$ Days** | 5,414 | **0.663** | 0.457 | 0.691 | 0.689 |
| **$H = 21$ Days** | 5,199 | **0.989** | 0.702 | 1.015 | 1.016 |
| **$H = 28$ Days** | 4,981 | **1.299** | 0.966 | 1.369 | 1.338 |
| **$H = 42$ Days** | 4,489 | **1.882** | 1.530 | 1.945 | 1.929 |
| **$H = 56$ Days** | 4,068 | **2.398** | 2.160 | 2.467 | 2.469 |

> [!NOTE]
> **Honest Prognostic Finding:**  
> When models are trained directly on future symptom change ($\Delta \text{motor\_UPDRS} = y_{t+H} - y_t$), error scales gracefully with horizon length. However, the machine learning models (Voice+Time MAE 1.338 at $H=28$d) still lose to the naive Zero-Change persistence baseline (MAE 1.299) and Per-Subject Trend (MAE 0.966). Negative results are reported faithfully.

#### 4.6 Demographic Subgroup Analysis (Sex & Age Stratification)

| Subgroup Stratum | Number of Subjects ($N$) | Number of Records ($n$) | MAE (Mean ± SD) | Weighted MAE | RMSE Mean |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Male (0)** | 28 | 4,008 | $7.017 \pm 3.484$ | $7.095$ | $7.441$ |
| **Female (1)** | 14 | 1,867 | $7.490 \pm 4.389$ | $7.589$ | $8.062$ |
| **Age < 60** | 14 | 1,877 | $7.399 \pm 3.602$ | $7.357$ | $7.917$ |
| **Age 60–70** | 15 | 2,127 | $6.496 \pm 4.029$ | $6.632$ | $6.861$ |
| **Age > 70** | 13 | 1,871 | $7.715 \pm 3.796$ | $7.853$ | $8.267$ |

</details>

---

### 4.7 Track B: Voice Screening Classifier (UCI 174, 32 Subjects)
*Evaluated under strict Subject-Wise GroupKFold ($k=5$) with Platt calibration and Nested Threshold Optimization.*

| Evaluation Metric | Nested Decision Threshold ($\theta \approx 0.68$) | Default Decision Threshold ($\theta = 0.50$) |
| :--- | :---: | :---: |
| **AUROC** | **0.5346** [0.295, 0.780] *(Chance = 0.50)* | 0.5346 [0.295, 0.780] |
| **PR-AUC** | **0.7809** *(PD Prev = 75.4% samples, 75.0% subjs)* | 0.7809 *(Baseline = 0.754)* |
| **Balanced Accuracy** | **53.7%** [38.3%, 73.0%] | 52.2% [42.2%, 67.2%] |
| **Sensitivity (Recall)** | **78.2%** [62.5%, 91.6%] | 87.8% [77.3%, 96.3%] |
| **Specificity** | **29.2%** [0.0%, 66.7%] | 16.7% [0.0%, 44.5%] |
| **Brier Score** | **0.2134** (Platt Calibrated) | 0.2583 (Uncalibrated) |

> [!WARNING]
> **Resolving the Legacy 93.2% Accuracy Illusion:**  
> The legacy Colab export (`neuro_vox_1.py`) claimed 93.2% accuracy by using unstratified random train/test splits. Because each patient provided 6–7 recordings, the model memorized individual vocal tracts across splits. Under honest subject-grouped cross-validation (`GroupKFold`) with nested threshold selection, real-world screening balanced accuracy is **53.7%** (with subject-level 95% CI spanning $[38.3\%, 73.0\%]$, crossing the 50% random chance line).

---

<details>
<summary><b>🛡️ Expand Track B Robustness, Harmonisation & Microphone Distortion Experiments</b></summary>

<br>

#### 4.8 Acoustic Confounder Experiment & Quantile Harmonisation
* An auxiliary classifier trained to distinguish sound-booth recordings (UCI 174) from home telemonitoring microphones (UCI 189) achieves **67.18% accuracy** using acoustic perturbation features alone.
* In cross-dataset transfer (UCI 174 to Figshare, $N=81$):
  - **Raw Unharmonized Transfer:** AUROC = **0.4878** [95% CI: 0.3598, 0.6095]
  - **Quantile Harmonized Transfer:** AUROC = **0.4692** [95% CI: 0.3433, 0.5886]
  - An unharmonized RF classifies recording source (UCI vs. Figshare) with **94.47% accuracy**.
* Non-linear quantile harmonisation reduces source classification accuracy from **94.47% down to 61.08%** (approaching 50.0% random chance), successfully neutralizing hardware confounding.

#### 4.9 Microphone Distortion & Noise Sensitivity Simulation

| Acoustic Condition | Signal Modification | Model Output (PD Prob) | Prediction Shift ($\Delta$) | Clinical Impact |
| :--- | :--- | :---: | :---: | :--- |
| **Clean Baseline** | None | 0.4462 | 0.0000 | Negative (Healthy) |
| **Gain (+6 dB / -6 dB)**| Amplitude scaled $\times 2.0 / 0.5$ | 0.4462 | 0.0000 | **Exact Invariance** (70 dB Normalization) |
| **Bandlimiting / Resampling**| 300–3400 Hz / 16k / 8k | 0.4462 | 0.0000 | Invariant |
| **Mild Noise (20 dB SNR)**| Gaussian white noise | 0.3771 | -0.0691 | Negative (Healthy) |
| **High Noise (12 dB SNR)**| Gaussian white noise | **0.8442** | **+0.3979** | ⚠️ **False-Positive Flip** |

*Takeaway:* 70 dB intensity normalization guarantees exact invariance to microphone gain. However, elevated ambient background noise (12 dB SNR) inflates jitter and shimmer, causing false-positive diagnostic flips. This justifies our mandatory **automated signal quality gate**.

</details>

---

## 5. Explainable AI & Cross-Fold Stability

To ensure clinician interpretability, NeuroVox incorporates dual-perspective **TreeSHAP** game-theoretic feature attribution.

<div align="center">
  <img src="reports/figures/shap_summary_beeswarm.png" alt="SHAP Beeswarm Summary Plot" width="85%" style="border-radius: 8px; margin: 15px 0;" />
  <p><i>Figure 5: SHAP Beeswarm summary displaying global impact of acoustic perturbation biomarkers on motor_UPDRS progression predictions.</i></p>
</div>

* **Cross-Fold Rank Stability:** Feature importance rankings remained highly consistent across all 5 subject-wise folds: **Mean Spearman $\rho = 0.773 \pm 0.046$** and **Mean Kendall $\tau = 0.584 \pm 0.041$**.
* **Primary Biomarkers:** Pitch Period Entropy (PPE), Recurrence Period Density Entropy (RPDE), and Harmonic-to-Noise Ratio (HNR) provide the strongest physiological signal.
* **Temporal Dynamics:** The cumulative rate of change (OLS slope so far) and baseline deviation ($\Delta$ from week 1) drive the progression signal over static single recordings.

---

## 6. Edge Hardware & Telemedicine Deployment

NeuroVox is architected for low-cost embedded edge deployment (outpatient kiosk or home telemonitoring). To guarantee maintainability and reproducibility, all audio ingestion is abstracted via the `AudioSource` interface (`src/audio_source.py`), ensuring the downstream screening gates, feature extraction, and ONNX models require zero changes when transitioning to physical hardware.

<div align="center">
  <img src="assets/slide10_edge_hardware.jpg" alt="Raspberry Pi Edge Hardware Architecture" width="95%" style="border-radius: 8px; margin: 15px 0;" />
  <p><i>Figure 6: Standalone edge hardware architecture: Raspberry Pi 4 edge workstation, USB studio condenser microphone, local SQLite history store, and touchscreen clinician interface.</i></p>
</div>

### 6.1 Hardware & Edge Benchmark Status Table

> [!WARNING]
> **Hardware Status Notice:** Physical Raspberry Pi 4 integration and calibrated USB microphone capture are scheduled for the next project phase in ~30 days. In this release, **all software sockets are hardware-ready**, and the benchmarks below were **measured on macOS Apple Silicon workstation, NOT on Raspberry Pi 4**. Physical edge metrics remain marked as `PENDING HARDWARE`. See [`docs/hardware_handoff.md`](docs/hardware_handoff.md) for the complete hardware bring-up checklist.

| Component / Metric | Status | Measured Value (Workstation) | Target Hardware (Pi 4 Kiosk) |
| :--- | :---: | :---: | :---: |
| **Audio Ingestion Sockets (`AudioSource`)** | ✅ IMPLEMENTED | `FileSource`, `BrowserMicSource` active | `UsbMicSource` (ALSA capture: **PENDING HARDWARE**) |
| **Acoustic Quality Screening Gate** | ✅ IMPLEMENTED | Fully functional (`src/features/quality.py`) | Config-driven thresholds in `config.yaml` |
| **ONNX Single-Sample Latency ($p50$)** | 📊 MEASURED | **0.0023 ms** ($2.3\,\mu\text{s}$, 405k/s) | Target: $<100\,\text{ms}$ (**PENDING HARDWARE**) |
| **ONNX Latency ($p95$ / $p99$)** | 📊 MEASURED | **0.0025 ms** / **0.0027 ms** | Target: $<150\,\text{ms}$ (**PENDING HARDWARE**) |
| **End-to-End Pipeline Latency ($p50$)** | 📊 MEASURED | **54.92 ms** (from WAV file) | Target: $<500\,\text{ms}$ (**PENDING HARDWARE**) |
| **End-to-End Pipeline Latency ($p95$)** | 📊 MEASURED | **59.73 ms** | Target: $<750\,\text{ms}$ (**PENDING HARDWARE**) |
| **Standalone Model Weights / Runtime RAM** | 📊 MEASURED | **321.5 KB** file / **$<45.0\,\text{MB}$** isolated engine | Target: $<45.0\,\text{MB}$ edge daemon |
| **Full Interactive App Memory (Peak RSS)** | 📊 MEASURED | **141.2 – 265.5 MB** | Monolithic Python / Streamlit app + dataframes |
| **Local Edge Telemetry Store** | ✅ IMPLEMENTED | SQLite schema verified (`scripts/record_session.py`) | Local offline store on MicroSD |

> [!NOTE]
> **Memory Specification Resolution:**  
> Previous documentation noted both "$<45$ MB" and "$265.5$ MB" for memory. These measure two distinct runtime modes:
> - **$<45.0$ MB:** The minimal memory footprint of the isolated ONNX model weights ($321.5$ KB) and lightweight ONNX Runtime engine in a headless edge kiosk daemon.
> - **$265.5$ MB:** The peak Resident Set Size (RSS) of the full monolithic Python process hosting Streamlit, pandas dataframes, SciPy signal processing, and interactive visualization charts.

Detailed Linux ALSA configuration, audio interface udev rules, and automated systemd service units are provided in [`docs/pi_deployment.md`](docs/pi_deployment.md) and [`docs/hardware_handoff.md`](docs/hardware_handoff.md).

---

## 7. Quick Start Guide

### 7.1 Automated Setup in 1 Minute
```bash
# Clone repository
git clone https://github.com/YashK-2006/NeuroVox.git
cd NeuroVox

# Create virtual environment and install dependencies
make setup
```

### 7.2 Run the research app
```bash
make app
# Launches Streamlit dashboard at http://localhost:8501
```

In **Subjects & voice screening**, add a pseudonym code, record consent, then select the subject. Upload a WAV or use browser capture and choose **Screen and save**. PASS and WARN recordings appear in the subject profile with the screening indicator, probability and quality flag. REJECT recordings are discarded. The chart shows change from this subject's baseline (the first accepted recording).

Profiles live on the Streamlit host in `data/subjects.db` and accepted audio in `data/recordings/`. Keep names and identifying details out of codes and notes. Voice can identify a person even when their code is pseudonymous. Use this local research app on a trusted host. The profile lets you export one subject's CSV or confirm deletion of their profile and WAVs. Keep downloaded CSVs private and delete exported copies separately. The indicator is for research use only. Raspberry Pi and USB microphone capture are **PENDING HARDWARE**.

### 7.3 Reproduce the Entire Experimental Pipeline
```bash
# Downloads raw data, executes unit tests, trains Track A & B, computes SHAP, evaluates
make all
```

### 7.4 Dockerized Deployment
```bash
# Launch containerized multi-tab application via Docker Compose
docker-compose -f docker/docker-compose.yml up --build
```

---

## 8. Repository Structure

```text
NeuroVox/
├── README.md                          # Executive summary, visual diagrams & benchmarks
├── guide.md                           # Comprehensive user and developer execution manual
├── literature_review_zeroth.md        # Formative 2024-2025 literature review & gap analysis
├── config.yaml                        # Central experimental & model hyperparameters
├── Makefile                           # Unified automation targets (setup, test, train, app)
├── pyproject.toml                     # Python package specifications and dependencies
├── requirements.txt                   # Pinned dependency requirements
├── Reviews/                           # Departmental presentation slides & SRM templates
│   ├── Project_Review_0.pptx          # Official SRM ECE Review-0 presentation (10 slides)
│   └── Template.pptx                  # Official SRM presentation master template
├── assets/                            # High-resolution illustrative figures & schematics
│   ├── intro_illustration.jpg         # Full pipeline medical illustration (Fig. 1)
│   ├── subject_leakage_concept.png    # Validation harness & leakage schematic (Fig. 2)
│   ├── longitudinal_progression_concept.png # Trajectory, forecast & conformal cone (Fig. 3)
│   ├── slide4_biomarker_mechanics.jpg # Vocal fold anatomy & dysarthria mechanics (Fig. 4)
│   └── slide10_edge_hardware.jpg      # Raspberry Pi 4 edge hardware workstation (Fig. 6)
├── src/                               # Modular application source code
│   ├── features/                      # Acoustic extraction, quality triage & causal features
│   ├── models/                        # Baseline models, LightGBM progression & screening
│   ├── explain/                       # Dual-perspective TreeSHAP stability modules
│   └── utils/                         # Config loaders, metrics & conformal calibrators
├── app/                               # Multi-tab clinical Streamlit web application
│   ├── streamlit_app.py               # Main dashboard controller
│   └── components/                    # Individual tabs (Screening, Progression, Insights)
├── reports/figures/                   # Generated SHAP beeswarms, clustermaps & timelines
├── artifacts/                         # Serialized ONNX models, scalers & metrics.json
├── docker/                            # Dockerfile and Docker Compose configurations
└── tests/                             # 19 automated unit and integration tests (100% pass)
```

---

## 9. Documentation Index

| Document | File Path | Scope & Target Audience |
| :--- | :--- | :--- |
| **Comprehensive Guide** | [`guide.md`](guide.md) | Step-by-step developer guide, CLI execution, simulation interpretation. |
| **Literature Review (Review-0)** | [`literature_review_zeroth.md`](literature_review_zeroth.md) | Analysis of 5 flagship 2024–2025 papers, gap formulation, title justification. |
| **Scientific Methods** | [`docs/methods.md`](docs/methods.md) | Formal mathematical methods writeup for academic reports and papers. |
| **Model Card** | [`docs/model_card.md`](docs/model_card.md) | Intended use, training data, performance bounds, ethical limitations. |
| **Dataset Card** | [`docs/data_card.md`](docs/data_card.md) | Provenance, cohort demographics, clinical rating scale documentation. |
| **Data Verification Notes** | [`docs/data_notes.md`](docs/data_notes.md) | Telemonitoring trial protocol, interpolation analysis, subject counts. |
| **Clinical Explainability** | [`docs/explainability.md`](docs/explainability.md) | Neurologist-oriented interpretation of SHAP feature attributions. |
| **Edge Pi Deployment** | [`docs/pi_deployment.md`](docs/pi_deployment.md) | ALSA drivers, udev rules, and systemd automation on Raspberry Pi 4. |

---

## 10. Research Team & Acknowledgments

* **Student Team (SRM Institute of Science and Technology, Kattankulathur):**
  * **GVS Keerthana** (Reg No: `RA2311004010373`)
  * **K Yash Karthik** (Reg No: `RA2311004010386`)
  * **P Bala Pramod** (Reg No: `RA2311004010403`)
* **Project Supervisor:**
  * **Dr. R. Srinath**, Assistant Professor, Department of Electronics and Communication Engineering

---

## 11. Citation

If you use NeuroVox, our causal feature pipeline, or our benchmark results in your research, please cite:

```bibtex
@misc{neurovox2026,
  author = {GVS Keerthana and K Yash Karthik and P Bala Pramod and R. Srinath},
  title = {NeuroVox: Time-Aware Explainable Machine Learning for Predicting Motor Symptom Progression in Early Parkinson's Disease Using Voice Biomarkers},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/YashK-2006/NeuroVox}}
}
```
