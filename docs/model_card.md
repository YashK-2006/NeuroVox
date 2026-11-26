# Model Card: NeuroVox Progression & Screening Ensembles (v2.2)

## 1. Model Details
* **Model Name:** NeuroVox Ensembles (Track A: Quantile & Conformal Progression Ensemble; Track B: Calibrated Screening Pipeline).
* **Model Version:** 2.2.0.
* **Release Date:** 2026-11-13.
* **Developers:** NeuroVox Research Team.
* **Model Types:**
  - **Track A (Progression):** Quantile LightGBM Ensemble with subject-grouped split-conformal and grouped 4-fold CV+ intervals, trained on causal time-aware features.
  - **Track B (Screening):** Calibrated Random Forest Classifier with in-fold SMOTE oversampling, extended cepstral feature representation (CPPS + 13 MFCCs + deltas), and quantile cross-source harmonisation.
* **Acoustic feature note:** The 16 base features are Praat/Parselmouth approximations of the MDVP feature set, not measurements from the MDVP instrument.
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
  - **Metrics:** MAE, RMSE, $R^2$, Spearman $\rho$, and empirical split-conformal vs. subject-grouped CV+ coverage and width.
* **Track B (Screening):**
  - **Validation Architecture:** 5-fold subject-wise GroupKFold on 32 parsed subjects, nested threshold selection, extended-feature ablation, microphone distortion simulations, and cross-dataset quantile harmonisation.
  - **Metrics:** AUROC, PR-AUC, Balanced Accuracy, Sensitivity, Specificity, Brier Score, and Domain Confounder Classification Accuracy.

---

## 5. Quantitative Results Summary

### Track A: Subject-Wise 5-Fold Cross-Validation (Nowcast motor_UPDRS)

| Model / Baseline | MAE (Mean ± SD) | RMSE (Mean ± SD) | $R^2$ | Spearman $\rho$ |
| :--- | :--- | :--- | :--- | :--- |
| **Persistence Baseline** *(Ceiling)* | $0.112 \pm 0.012$ | $0.716 \pm 0.129$ | $0.991$ | $0.994$ |
| **Linear Extrapolation** | $0.732 \pm 0.168$ | $1.444 \pm 0.320$ | $0.963$ | $0.971$ |
| **Population Fixed-Effect Regression (LMM unseen-subject mode)** | $7.111 \pm 0.760$ | $8.240 \pm 0.519$ | $-0.175$ | $0.165$ |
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
| **Subject-Grouped 4-Fold CV+** | **$98.53\% \pm 2.78\%$** | $39.99$ pts | $[92.96\%, 100.0\%]$ |

*Empirical Finding & Clinical Caveat:* The implementation is subject-grouped 4-fold CV+, not classical leave-one-subject-out Jackknife+. It observed at least 92.96% coverage across held-out folds; this empirical result is not a finite-sample guarantee. Mean interval width is **39.99 UPDRS points** on a 0–108 scale, clinically uninformative for daily outpatient titration.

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
| **Base 16 MDVP approximations** | 16 | 0.5286 | 0.7685 | 59.61% | 77.55% | 41.67% | 0.2003 |
| **Extended 43 Features** | 16 approximations + CPPS + 26 MFCCs | **0.5446** | 0.7676 | **61.33%** | **78.91%** | **43.75%** | **0.1959** |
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
| **Quantile Harmonisation** | **61.08%** | 0.4692 [0.3433, 0.5886] | 0.4440 [0.3504, 0.5446] |

---

## 6. Host Runtime Measurements & Hardware Status

All measurements below are on **macOS-27.2.1 arm64, Python 3.12.16; NOT on Raspberry Pi 4**. Source: `artifacts/edge_benchmark.json`.

* **ONNX progression model:** 10,000 single-sample calls after 100 warmups; p50/p95/p99 = 0.0048/0.0050/0.0055 ms.
* **WAV screening pipeline:** FileSource → quality gate → 16-feature extraction → Track B classifier; p50/p95/p99 = 104.92/117.99/182.15 ms over 100 calls after 5 warmups.
* **Measured peak RSS:** isolated ONNX Runtime/model process 138.16 MB; isolated Streamlit AppTest session process 445.06 MB; legacy export/benchmark process 263.64 MB including its Python dependencies. The earlier `<45 MB` estimate was not measured and is withdrawn.
* **PENDING HARDWARE:** Raspberry Pi latency and memory, USB microphone acquisition, ALSA configuration, gain calibration, quality-gate/CUSUM recalibration on real recordings, and touchscreen kiosk operation. See `docs/hardware_handoff.md`.

---

## 7. Ethical Considerations & Disclaimers

> [!CAUTION]
> **Academic Prototype Disclaimer:** NeuroVox is an educational prototype. Machine learning predictions must never supersede professional medical consultation. Daily UPDRS scores in the telemonitoring dataset were linearly interpolated between 3-month clinic visits.
