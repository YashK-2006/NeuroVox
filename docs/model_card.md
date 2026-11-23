# Model Card: NeuroVox Progression & Screening Ensembles (v2.2)

## 1. Model Details
* **Model Name:** NeuroVox Ensembles (Track A: Quantile & Conformal Progression Ensemble; Track B: Calibrated Screening Pipeline).
* **Model Version:** 2.2.0.
* **Release Date:** 2026-11-13.
* **Developers:** NeuroVox Research Team.
* **Model Types:**
  - **Track A (Progression):** Quantile LightGBM Ensemble with Subject-Grouped Split-Conformal & Jackknife+ Cross-Conformal Prediction Intervals, trained on strictly causal time-aware vocal features.
  - **Track B (Screening):** Calibrated Random Forest Classifier with in-fold SMOTE oversampling, extended cepstral feature representation (CPPS + 13 MFCCs + deltas), and quantile cross-source harmonisation.
* **License:** MIT License.
* **Academic Disclaimer:** Mandatory non-medical device academic research prototype.

---

## 2. Intended Use
* **Primary Intended Use:** Academic and biomedical AI research on modeling longitudinal symptom progression in neurodegenerative disorders using non-invasive acoustic voice biomarkers.
* **Primary Users:** Researchers in biomedical signal processing, machine learning, and computational neurology.
* **Out-of-Scope & Prohibited Uses:**
  - **NOT A MEDICAL DEVICE:** Must **NEVER** be used as a diagnostic tool, clinical prognostic device, or medical decision support system.
  - Must not be used to initiate, alter, or terminate medication regimens (e.g., Levodopa titration).
  - Must not be deployed in real-time emergency or unvalidated clinical environments.

---

## 3. Factors & Cohort Demographics
* **Cohort Demographics (UCI 189 Telemonitoring):**
  - $N = 42$ individuals with early-stage Parkinson's disease.
  - Sex: 28 Male (66.7%), 14 Female (33.3%).
  - Age: $64.8 \pm 8.9$ years (range: 36–85).
  - Geographic/Acoustic Environment: At-home telemonitoring recordings via calibrated head-mounted microphone device (AHTD).
* **Cohort Demographics (UCI 174 Screening):**
  - $N = 32$ unique parsed subjects (24 PD, 8 Healthy Controls).
  - Controlled acoustic booth recordings.
* **Cohort Demographics (External Figshare Telehealth Audio):**
  - $N = 81$ subjects (40 PD, 41 Healthy Controls).
  - Mobile telehealth recordings.

---

## 4. Evaluation Strategy & Metrics
* **Track A (Progression):**
  - **Validation Architecture:** 5-fold Subject-Wise GroupKFold (zero patient leakage), Temporal Forward-Chaining ($\le 90$d $\to > 90$d on held-out subjects), Multi-Horizon Prognostic Sensitivity ($H=7$ to $56$ days), and Subgroup Analysis (by sex and age band).
  - **Metrics:** MAE, RMSE, $R^2$, Spearman $\rho$, Split-Conformal Coverage vs. Jackknife+ Cross-Conformal Coverage and Width.
* **Track B (Screening):**
  - **Validation Architecture:** 5-fold Subject-Wise GroupKFold on 32 parsed subjects, Extended Feature Ablation (16 MDVP vs 43 Extended), Microphone Distortion Simulations, and Cross-Dataset Quantile Harmonisation.
  - **Metrics:** AUROC, PR-AUC, Balanced Accuracy, Sensitivity, Specificity, Brier Score, and Domain Confounder Classification Accuracy.

---

## 5. Quantitative Results Summary

### Track A: Subject-Wise 5-Fold Cross-Validation (Nowcast motor_UPDRS)

| Model / Baseline | MAE (Mean ± SD) | RMSE (Mean ± SD) | $R^2$ | Spearman $\rho$ |
| :--- | :--- | :--- | :--- | :--- |
| **Persistence Baseline** *(Ceiling)* | $0.112 \pm 0.012$ | $0.716 \pm 0.129$ | $0.991$ | $0.994$ |
| **Linear Extrapolation** | $0.732 \pm 0.168$ | $1.444 \pm 0.320$ | $0.963$ | $0.971$ |
| **Linear Mixed Effects (LMM)** | $7.110 \pm 0.944$ | $8.217 \pm 0.751$ | $-0.159$ | $0.000$ |
| **Mean Baseline** | $7.110 \pm 0.944$ | $8.217 \pm 0.751$ | $-0.159$ | $0.000$ |
| **LightGBM Regressor** | $7.216 \pm 1.151$ | $8.480 \pm 0.995$ | $-0.273$ | $0.152$ |
| **Random Forest Regressor** | $7.268 \pm 1.242$ | $8.866 \pm 1.169$ | $-0.410$ | $0.197$ |
| **Ridge Regression CV** | $7.676 \pm 1.679$ | $9.105 \pm 2.116$ | $-0.450$ | $0.161$ |

### Track A: Demographic Subgroup Analysis (Nowcast Error by Subgroup)

| Subgroup Stratum | Number of Subjects ($N$) | Number of Samples ($n$) | MAE (Mean ± SD) | Weighted MAE | RMSE Mean |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Male (0)** | 28 | 4,008 | $7.017 \pm 3.484$ | $7.095$ | $7.441$ |
| **Female (1)** | 14 | 1,867 | $7.490 \pm 4.389$ | $7.589$ | $8.062$ |
| **Age < 60** | 14 | 1,877 | $7.399 \pm 3.602$ | $7.357$ | $7.917$ |
| **Age 60–70** | 15 | 2,127 | $6.496 \pm 4.029$ | $6.632$ | $6.861$ |
| **Age > 70** | 13 | 1,871 | $7.715 \pm 3.796$ | $7.853$ | $8.267$ |

*Cohort Size Caveat:* Total cohort comprises $N=42$ subjects. Confidence intervals across demographic strata overlap broadly; inter-patient severity offsets dominate over demographic biases.

### Track A: Uncertainty & Conformal Calibration (Nominal Coverage = 90%)

| Calibration Architecture | Empirical Coverage (Mean ± SD) | Mean Interval Width | Fold Coverages Range |
| :--- | :--- | :--- | :--- |
| **v2.1 Split-Conformal** | $81.19\% \pm 20.3\%$ | $31.00$ pts | $[41.3\%, 96.1\%]$ |
| **v2.2 Jackknife+ Cross-Conformal** | **$98.53\% \pm 2.78\%$** | $39.99$ pts | $[93.0\%, 100.0\%]$ |

*Empirical Finding & Clinical Caveat:* Jackknife+ cross-conformal prediction provides valid coverage across all held-out folds ($\ge 93\%$), eliminating the fold vulnerability of split-conformal. However, its mean interval width of **~40.0 UPDRS points** on a 0–108 scale is clinically uninformative for daily outpatient titration, reflecting severe inter-subject baseline severity differences rather than purely modeling uncertainty.

### Track A: Multi-Horizon Prognostic Sensitivity Analysis (Predicting $\Delta \text{motor\_UPDRS}$)

| Forecast Horizon ($H$) | Sample Pairs ($N$) | Zero-Change MAE | Linear Trend MAE | Time-Only MAE | Voice + Time MAE |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$H = 7$ Days** | 5,799 | **0.326** | 0.234 | 0.344 | 0.337 |
| **$H = 14$ Days** | 5,414 | **0.663** | 0.457 | 0.691 | 0.689 |
| **$H = 21$ Days** | 5,199 | **0.989** | 0.702 | 1.015 | 1.016 |
| **$H = 28$ Days** | 4,981 | **1.299** | 0.966 | 1.369 | 1.338 |
| **$H = 42$ Days** | 4,489 | **1.882** | 1.530 | 1.945 | 1.929 |
| **$H = 56$ Days** | 4,068 | **2.398** | 2.160 | 2.467 | 2.469 |

*Prognostic Takeaway:* When models are configured strictly to predict future symptom change ($\Delta \text{motor\_UPDRS} = y_{t+H} - y_t$), error scales smoothly with horizon length. Machine learning models (Voice+Time MAE 1.338 at 28d) still lose to the naive Zero-Change persistence baseline (MAE 1.299) and Per-Subject Trend (MAE 0.966), showing that acoustic features contribute negligible incremental trajectory signal over short-to-medium horizons.

### Track B: Audio Extractor Feature Ablation (Subject-Wise CV, 32 Subjects)

| Feature Set | Features Extracted | AUROC | PR-AUC | Balanced Accuracy | Sensitivity | Specificity | Brier Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Base 16 MDVP** | 16 | 0.5286 | 0.7685 | 59.61% | 77.55% | 41.67% | 0.2003 |
| **Extended 43 Features** | 16 MDVP + CPPS + 26 MFCCs | **0.5446** | 0.7676 | **61.33%** | **78.91%** | **43.75%** | **0.1959** |
| **Delta Improvement** | +27 Features | **+0.0160** | -0.0009 | **+1.72%** | **+1.36%** | **+2.08%** | **-0.0044** |

### Track B: Microphone Robustness Simulation

| Acoustic Condition | Distortion Applied | Predicted PD Probability | Probability Shift ($\Delta$) | Screening Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Clean Baseline** | None (Original phonation) | 0.4462 | 0.0000 | Negative (Healthy) |
| **Linear Gain (+6 dB)** | Amplitude scaling $\times 2.0$ | 0.4462 | 0.0000 | **Invariant** (70 dB SPL Normalization) |
| **Linear Gain (-6 dB)** | Amplitude scaling $\times 0.5$ | 0.4462 | 0.0000 | **Invariant** (70 dB SPL Normalization) |
| **Bandlimiting** | 300–3,400 Hz Telephone Band | 0.4462 | 0.0000 | Invariant |
| **Resampling (16 kHz)** | Downsample from 44.1 kHz | 0.4462 | 0.0000 | Invariant |
| **Resampling (8 kHz)** | Downsample from 44.1 kHz | 0.4462 | 0.0000 | Invariant |
| **Mild Noise (20 dB SNR)**| Additive Gaussian White Noise | 0.3771 | -0.0691 | Negative (Healthy) |
| **High Noise (12 dB SNR)**| Additive Gaussian White Noise | **0.8442** | **+0.3979** | **False-Positive Flip** |

### Track B: Domain Shift & Quantile Harmonisation

| Harmonisation Method | Source Classifier Acc (UCI vs Figshare) | UCI $\to$ Figshare AUROC [95% CI] | Figshare $\to$ UCI AUROC [95% CI] |
| :--- | :--- | :--- | :--- |
| **Raw Unharmonized** | **94.47%** | 0.4878 [0.3598, 0.6095] | 0.4048 [0.3058, 0.5016] |
| **Per-Source Z-Score** | 82.25% | 0.4753 | 0.5959 |
| **Quantile Harmonisation** | **61.08%** *(Drops toward 50%)* | 0.4692 [0.3433, 0.5886] | 0.4440 [0.3551, 0.5332] |

---

## 6. Edge Runtime & Deployment (Raspberry Pi 4 / 5)

* **Hardware Integration Status:** **PENDING HARDWARE** (Software sockets fully functional; see `docs/hardware_handoff.md`).
* **ONNX Model Export:** Exported to `artifacts/progression_model.onnx` via `onnxmltools` (opset 15, size: 321.55 KB).
* **Workstation Measured Latency:** Single-sample inference latency is 0.0023 ms ($p50$), 0.0025 ms ($p95$). Full audio pipeline from WAV file is 54.92 ms ($p50$). *(Measured on macOS Apple Silicon, NOT on Raspberry Pi 4).*
* **Memory Distinction:** Minimal ONNX engine requires < 45 MB RAM; monolithic Streamlit Python application consumes 141–265 MB peak RSS with dataframes loaded.
* **Hardware Guidelines:** USB condenser microphone with 16-bit 44.1 kHz capture required; analog 3.5mm onboard jacks prohibited due to single-board switching noise. Refer to `docs/pi_deployment.md` and `docs/hardware_handoff.md`.

---

## 7. Ethical Considerations & Disclaimers

> [!CAUTION]
> **Academic Prototype Disclaimer:** NeuroVox is an educational prototype. Machine learning predictions must never supersede professional medical consultation. Daily UPDRS scores in the telemonitoring dataset were linearly interpolated between 3-month clinic visits.
