# Model Card: NeuroVox Progression & Screening Ensembles

## 1. Model Details
* **Model Name:** NeuroVox Ensembles (Track A: Quantile Progression Ensemble; Track B: Calibrated Screening Pipeline).
* **Model Version:** 2.1.0.
* **Release Date:** 2026-11-13.
* **Developers:** NeuroVox Research Team.
* **Model Types:**
  - **Track A (Progression):** Quantile LightGBM Ensemble (point estimation via Huber/L2 objective, 90% prediction intervals via $\alpha=0.05$ and $\alpha=0.95$ pinball quantile objectives) trained on strictly causal time-aware vocal features.
  - **Track B (Screening):** Calibrated Random Forest Classifier with SMOTE oversampling applied strictly inside training cross-validation splits and Platt probability calibration.
* **License:** MIT License.
* **Feedback & Repository:** Educational / Academic Research Project.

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
  - $N = 32$ subjects (24 PD, 8 Healthy Controls).
  - Controlled acoustic booth recordings.

---

## 4. Evaluation Strategy & Metrics
* **Track A (Progression):**
  - **Validation Architecture:** 5-fold Subject-Wise GroupKFold (zero patient leakage) and Temporal Forward-Chaining (early study $\le 90$d $\to$ late study $> 90$d on held-out subjects).
  - **Metrics:** Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), Coefficient of Determination ($R^2$), Spearman Rank Correlation ($\rho$), Empirical Coverage of 90% Prediction Intervals, and 95% Percentile Bootstrap Confidence Intervals.
* **Track B (Screening):**
  - **Validation Architecture:** 5-fold Subject-Wise GroupKFold on 32 parsed subjects.
  - **Metrics:** Area Under the ROC Curve (AUROC), Precision-Recall AUC (PR-AUC), Balanced Accuracy, Sensitivity, Specificity, and Brier Score before and after calibration.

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
| **ElasticNet CV** | $7.661 \pm 1.395$ | $8.982 \pm 1.510$ | $-0.405$ | $-0.015$ |

*Note on Persistence:* Persistence represents an **information-advantaged ceiling, not a competitor**: it presumes prior recent physical clinic exams, which defeats the purpose of at-home voice telemonitoring.

### Track A: Personalised Progression Benchmark (Target: $\Delta \text{motor\_UPDRS} = y_t - y_{\text{base}}$)

| Model / Baseline | MAE | RMSE | $R^2$ | Spearman $\rho$ | Bootstrap 95% CI (MAE) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Zero-Change Baseline** | 2.978 | 4.193 | -0.132 | 0.000 | [2.90, 3.05] |
| **Per-Subject Linear Trend** | 0.444 | 0.759 | 0.963 | 0.985 | [0.42, 0.47] |
| **Training Mean** | 2.865 | 3.939 | 0.001 | 0.000 | [2.79, 2.94] |
| **Ridge Regression CV** | 2.859 | 3.948 | -0.004 | 0.163 | [2.79, 2.93] |
| **Random Forest** | 2.818 | 3.962 | -0.011 | 0.203 | [2.75, 2.89] |
| **LightGBM Regressor** | **2.809** | 4.048 | -0.055 | 0.178 | [2.74, 2.88] |

### Track A: Feature Ablation (Voice Trajectory vs. Time-Only)

| Feature Set | Features Count | MAE | RMSE | $R^2$ | Spearman $\rho$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Time-Only (`days_since_baseline`)** | 1 | **2.767** | 3.998 | -0.030 | 0.198 |
| **Voice-Only (Deltas + Slopes)** | 32 | 2.852 | 4.015 | -0.038 | 0.196 |
| **Voice + Time Combined** | 33 | 2.809 | 4.048 | -0.056 | 0.178 |

*Clinical Finding:* Elapsed time alone (`days_since_baseline`, MAE 2.767) matches the combined model (MAE 2.809). Voice perturbation features add negligible incremental progression signal beyond elapsed duration in a 6-month trial on interpolated UPDRS labels.

### Track A: Uncertainty & Subject-Grouped Conformal Prediction (90% Nominal Confidence)

| Split / Fold | Test Subjects | Test Samples | Conformal Margin (± pts) | Mean Width | Empirical Coverage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fold 1** | 8 | 1,137 | 15.59 | 31.18 | **86.0%** |
| **Fold 2** | 9 | 1,233 | 18.85 | 37.71 | **95.8%** |
| **Fold 3** | 8 | 1,139 | 19.47 | 38.93 | **92.3%** |
| **Fold 4** | 8 | 1,139 | 15.29 | 30.59 | **87.0%** |
| **Fold 5** | 9 | 1,227 | 9.69 | 19.38 | **41.7%** |
| **Overall Pool** | **42** | **5,875** | - | **31.56** | **80.2%** |

*Comparison:* Replaces standard uncalibrated quantile gradient boosting (which achieved only 44.3% coverage due to inter-subject shift) with rigorous subject-grouped conformal calibration (80.2% overall, 80.6% ± 19.8% mean fold coverage).

### Track A: Additional Target Tasks (T2 Forecast & T3 Velocity Classification)

* **Target T2 (28-day Forecast $\Delta \text{motor\_UPDRS}$, $N=4,981$):**
  - Subject-Wise CV: Mean baseline MAE = 1.252; LightGBM MAE = 1.290, Spearman $\rho = 0.121$.
  - Temporal CV (Train $\le 90$d, Test $> 90$d): LightGBM MAE = 1.133, Spearman $\rho = 0.569$.
* **Target T3 (Progression Velocity Classification: Rapid Progressors $\beta_i \ge 0.05$):**
  - Subject-Wise CV: Random Forest AUROC = 0.525, LightGBM AUROC = 0.471, Logistic Regression AUROC = 0.482.
  - Temporal CV: Random Forest AUROC = 0.610.

### Track B: Screening Classifier (Subject-Wise GroupKFold, 32 Subjects)

| Metric | Optimal Threshold ($\theta = 0.64$) | Default Threshold ($\theta = 0.50$) |
| :--- | :--- | :--- |
| **AUROC** | 0.5346 | 0.5346 |
| **PR-AUC** | 0.7809 | 0.7809 |
| **Balanced Accuracy** | 56.1% | 52.2% |
| **Sensitivity** | 76.9% | 87.8% |
| **Specificity** | 35.4% | 16.7% |
| **Brier Score (Calibrated)** | 0.2134 (Raw: 0.2583) | 0.2134 |

---

## 6. Critical Methodological Findings

1. **Persistence as an Information-Advantaged Ceiling:**
   - In the Tsanas et al. trial, physical clinical exams occurred only at months 0, 3, and 6; daily intermediate UPDRS values were generated via linear interpolation. Persistence trivially achieves MAE 0.112 because it has access to prior clinical assessments. On unseen patients without prior exams, voice models achieve nowcast MAE ~7.2, and personalised progression achieves MAE 2.81.
2. **Subject-Leakage Reality in Screening:**
   - Legacy Colab prototypes reporting 93.2% accuracy suffered from severe subject leakage (identical subjects in train and test splits). Under strict subject-grouped cross-validation across 32 parsed subjects, balanced accuracy drops to 56.1%.
3. **Voice Trajectory vs. Elapsed Time:**
   - On the personalised progression task, elapsed time alone (`days_since_baseline`) achieves MAE 2.767, matching the combined voice+time model (MAE 2.809).
4. **Hardware Domain Shift:**
   - A data-source classifier discriminates between sound-booth and at-home telemonitoring microphones with 67.2% accuracy solely from vocal features, highlighting hardware sensitivity.

---

## 7. Ethical Considerations & Disclaimers

> [!CAUTION]
> **Academic Prototype Disclaimer:** NeuroVox is an educational prototype. Machine learning predictions must never supersede professional medical consultation.

