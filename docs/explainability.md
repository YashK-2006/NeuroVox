# Explainability & Clinical Interpretation Report

**Project:** NeuroVox: Time-Aware Explainable ML for Predicting Motor Symptom Progression in Early Parkinson's Disease  
**Model Architecture:** Quantile LightGBM Ensemble with TreeExplainer Attribution  
**Cohort:** UCI Telemonitoring ($N = 42$ subjects, 5,875 recordings)  
**Date:** 2026-11-13  

---

## 1. Executive Summary of Explainability Findings

Using SHAP (SHapley Additive exPlanations) TreeExplainer alongside empirical permutation importance and cross-validation stability analysis, we addressed two core clinical questions:
1. **WHICH vocal biomarkers drive progression predictions?**
2. **WHICH temporal representation patterns carry the predictive signal?**

All interpretations below are derived strictly from empirical model outputs without speculation.

---

## 2. Which Biomarkers Drive the Model?

When SHAP feature attributions are aggregated across all temporal representations (lags, rolling statistics, baseline deltas, cumulative slopes, and raw values), the top vocal biomarkers by cumulative attribution are:

1. **Pitch Period Entropy (PPE):**
   - Dominates overall feature importance. Higher PPE (greater disorder in speech fundamental frequency modulation) consistently pushes predicted `motor_UPDRS` upward.
2. **Recurrence Period Density Entropy (RPDE):**
   - Measures vocal tract non-linearity and periodicity entropy. Elevated RPDE correlates with higher motor impairment.
3. **Harmonic-to-Noise Ratio (HNR):**
   - Negative correlation with motor progression: higher HNR (clearer acoustic harmonics relative to turbulent glottal noise) lowers predicted UPDRS, while reduced HNR increases predicted severity.
4. **Shimmer & Jitter Variants:**
   - Perturbation in amplitude (Shimmer:APQ11, Shimmer(dB)) and fundamental frequency (Jitter:RAP, Jitter:PPQ5) provide secondary acoustic evidence of dysphonia.

---

## 3. Which Temporal Patterns Carry Signal?

Feature attribution broken down by temporal feature type demonstrates:

1. **Cumulative Rate of Change (OLS Slope So Far):**
   - Contributes substantially to progression trajectory tracking. A positive rate of change in PPE or Shimmer over preceding weeks signals motor deterioration.
2. **Baseline Delta ($\Delta$ from Initial Week):**
   - Measuring deviation from the individual patient's own baseline voice provides normalization against natural inter-speaker pitch and timber variation.
3. **Rolling Averages (7-day and 14-day Windows):**
   - Filters high-frequency diurnal phonation noise, stabilizing the signal against single-recording anomalies.
4. **Immediate Lags (Lag-1 and Lag-2):**
   - Provide localized continuity, capturing day-to-day autocorrelation.

---

## 4. Stability Analysis Across Cross-Validation Folds

A common flaw in ML explainability is that feature importance rankings fluctuate dramatically between data splits. We evaluated SHAP rank stability across all 5 subject-wise cross-validation folds:
* **Mean Spearman Rank Correlation:** $\rho = 0.773 \pm 0.046$
* **Mean Kendall Tau:** $\tau = 0.584 \pm 0.041$

This confirms high ranking agreement across unseen subject cohorts: the top vocal features identified by the model remain consistent regardless of which patient subset is held out.

Furthermore, **Permutation Importance** sanity-checking confirmed that the primary features identified by TreeExplainer (PPE, RPDE, HNR, and baseline slopes) also caused the largest drop in empirical validation performance when randomly permuted.

---

## 5. Critical Caveats & Clinical Limitations

> [!WARNING]
> **Important Caveats on Interpretation:**
> 1. **Correlation vs Causation:** Vocal biomarker degradation reflects laryngeal motor control impairment (dysarthria/dysphonia); it does not cause generalized motor progression.
> 2. **Interpolated Targets Reality:** Because physical UPDRS scores were evaluated at 3-month intervals with linear interpolation in between, the cumulative linear slopes inherently align with the ground truth generation process.
> 3. **Non-Medical Disclaimer:** These attributions describe the mathematical mechanics of the machine learning ensemble and must not be used to direct patient clinical care.
