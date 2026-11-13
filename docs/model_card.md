# Model Card: NeuroVox Progression & Screening Ensembles

## 1. Model Details
* **Model Name:** NeuroVox Ensembles (Track A: Quantile Progression Ensemble; Track B: Calibrated Screening Pipeline).
* **Model Version:** 2.0.0.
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
| **Persistence Baseline** | $0.112 \pm 0.012$ | $0.716 \pm 0.129$ | $0.991$ | $0.994$ |
| **Linear Extrapolation** | $0.732 \pm 0.168$ | $1.444 \pm 0.320$ | $0.963$ | $0.971$ |
| **Linear Mixed Effects (LMM)** | $7.110 \pm 0.944$ | $8.217 \pm 0.751$ | $-0.159$ | $0.000$ |
| **Mean Baseline** | $7.110 \pm 0.944$ | $8.217 \pm 0.751$ | $-0.159$ | $0.000$ |
| **LightGBM Regressor** | $7.216 \pm 1.151$ | $8.480 \pm 0.995$ | $-0.273$ | $0.152$ |
| **Random Forest Regressor** | $7.268 \pm 1.242$ | $8.866 \pm 1.169$ | $-0.410$ | $0.197$ |
| **Ridge Regression CV** | $7.676 \pm 1.679$ | $9.105 \pm 2.116$ | $-0.450$ | $0.161$ |
| **ElasticNet CV** | $7.661 \pm 1.395$ | $8.982 \pm 1.510$ | $-0.405$ | $-0.015$ |

* **Empirical Uncertainty Coverage (90% Nominal Interval):** 44.3% (Mean width = 12.11 UPDRS points).

### Track B: Screening Classifier (Subject-Wise GroupKFold)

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

1. **Why Persistence Outperforms Voice Models:**
   - In the Tsanas et al. trial, physical clinical exams occurred only at months 0, 3, and 6; daily intermediate UPDRS values were generated via linear interpolation. Because the ground truth is piece-wise linear, the last known value and linear trends trivially achieve MAE $< 1.0$.
2. **The Subject-Leakage Reality in Screening:**
   - Legacy Colab prototypes reporting 93.2% accuracy suffered from severe subject leakage (identical subjects in train and test splits). Under strict subject-grouped cross-validation, accuracy drops to ~56%, reflecting the genuine difficulty of zero-shot acoustic screening across diverse human vocal anatomies.
3. **Hardware Domain Shift:**
   - A data-source classifier discriminates between sound-booth and at-home telemonitoring microphones with 67.2% accuracy solely from vocal features, highlighting hardware sensitivity.

---

## 7. Ethical Considerations & Disclaimers

> [!CAUTION]
> **Academic Prototype Disclaimer:** NeuroVox is an educational prototype. Machine learning predictions must never supersede professional medical consultation.
