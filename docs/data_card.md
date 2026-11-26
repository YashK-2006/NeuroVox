# Data Card: NeuroVox Datasets

## 1. Dataset Identification

* **Dataset Names:**
  1. UCI Parkinson's Telemonitoring Dataset (UCI ML Repository #189)
  2. UCI Parkinson's Voice Screening Dataset (UCI ML Repository #174)
  3. External Sustained Vowel Audio Dataset (Figshare / In-the-wild benchmark)
* **Project:** Time-Aware Explainable ML for Predicting Motor Symptom Progression in Early Parkinson's Disease Using Voice Biomarkers (NeuroVox)
* **Domain:** Biomedical Voice Signal Processing / Computational Neurology

---

## 2. Dataset Descriptions & Provenance

### Dataset 1: UCI Telemonitoring (ID 189)
* **Origin:** National Center for Voice and Speech (Denver, CO) in collaboration with Oxford University.
* **Dataset record/citation:** [Tsanas & Little, Parkinsons Telemonitoring, UCI, DOI 10.24432/C5ZS3N](https://doi.org/10.24432/C5ZS3N). Scientific paper: Tsanas et al. (2010), *Accurate telemonitoring of Parkinson’s disease progression by non-invasive speech tests*, IEEE Trans. Biomed. Eng., 57(4):884–893.
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0), per the [UCI dataset record](https://archive.ics.uci.edu/dataset/189/parkinsons).
* **Format:** Tabular CSV, 5,875 records $\times$ 22 fields.
* **Cohort Demographics:**
  - $N = 42$ individuals with early-stage idiopathic Parkinson's disease.
  - Sex balance: 28 Male (66.7%), 14 Female (33.3%).
  - Age: $64.8 \pm 8.9$ years (range 36–85).
  - Time in study: $180 \pm 35$ days (test_time range: $-4.3$ to $215.5$ days).
* **Measurements:** 16 voice perturbation and acoustic measures per phonation + patient age, sex, test time, motor_UPDRS, and total_UPDRS.

### Dataset 2: UCI Parkinsons (ID 174)
* **Origin:** Department of Neurology, Defiance Regional Medical Center, Ohio.
* **Dataset record/citation:** [Little, Parkinsons, UCI, DOI 10.24432/C59C74](https://doi.org/10.24432/C59C74). Scientific paper: Little et al. (2007), *Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection in Parkinson's Disease*, BioMedical Eng. OnLine, 6:23.
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0), per the [UCI dataset record](https://archive.ics.uci.edu/dataset/174/parkinsons).
* **Format:** Tabular CSV, 195 records $\times$ 24 fields.
* **Cohort Demographics:**
  - $N = 32$ unique parsed subjects (24 Parkinson's Disease, 8 Healthy Controls). Note: Although the abstract of Little et al. (2007) and the UCI catalog page cite "31 people, 23 with Parkinson's", the raw dataset file `parkinsons.data` contains 32 distinct subject ID tokens (`S01`–`S50`). This represents an off-by-one documentation typo in the original text; all 32 subjects are preserved and grouped cleanly.
  - 195 sustained `/a/` vowel recordings (approx. 6–7 phonations per subject).
* **Measurements:** 22 vocal acoustic features including MDVP jitter, shimmer, pitch range, harmonicity, RPDE, DFA, and pitch period entropy (PPE).

### Dataset 3: Voice Samples for Patients with Parkinson's Disease and Healthy Controls (Figshare)
* **Dataset record/citation:** Prior, F., Virmani, T., Iyer, A., Larson-Prior, L., Kemp, A., Rahmatallah, Y., Pillai, L., & Glover, A. (2023). [Voice Samples for Patients with Parkinson's Disease and Healthy Controls](https://doi.org/10.6084/m9.figshare.23849127), Figshare.
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0), per the [Figshare record](https://figshare.com/articles/dataset/Voice_Samples_for_Patients_with_Parkinson_s_Disease_and_Healthy_Controls/23849127).
* **Format and use:** 81 WAV recordings of prolonged `/a/` phonation from participant phones; 40 PD and 41 healthy-control recordings. Included only in the cross-dataset transfer analysis.

---

## 3. Class Balance & Target Distributions

### Telemonitoring (Track A):
* **Target `motor_UPDRS`:**
  - Minimum: 5.04
  - 25th percentile: 15.00
  - Median: 20.87
  - Mean $\pm$ SD: $21.30 \pm 8.13$
  - 75th percentile: 27.58
  - Maximum: 39.51
* **Subject Longitudinal Progression Rate:**
  - Substantial inter-individual heterogeneity: some subjects show rapid motor deterioration ($\Delta \text{UPDRS} > 0.05$ points/day), while others exhibit stable or slightly improving motor performance due to medication titration.

### Screening (Track B):
* **Row-level Class Balance:**
  - Positive (PD, `status = 1`): 147 recordings (75.4%)
  - Negative (Healthy, `status = 0`): 48 recordings (24.6%)
* **Subject-level Class Balance:**
  - Positive (PD): 24 individuals (75.0%)
  - Negative (Healthy): 8 individuals (25.0%)

---

## 4. Known Biases & Methodological Constraints

1. **Small Cohort Size ($N=42$ and $N=32$):**
   - High risk of overfitting if subject-level clustering is neglected.
   - Validation must employ strict subject-grouped cross-validation (`GroupKFold` on `subject#`).
2. **Interpolated Clinical UPDRS:**
   - As documented in `docs/data_notes.md`, physical UPDRS evaluations were only conducted at months 0, 3, and 6. Daily UPDRS labels were generated via linear interpolation. Persistence and linear trajectory models must be benchmarked against this ground reality.
3. **Controlled Recording Hardware vs. Real-World Audio:**
   - UCI 189 utilised a standardized At-Home Testing Device (AHTD) with a calibrated head-mounted acoustic microphone.
   - UCI 174 utilised a high-fidelity head-mounted condenser microphone in an acoustic booth.
   - Direct generalization to commodity laptop or smartphone microphones is subject to significant hardware and acoustic domain shift.
4. **Gender Imbalance:**
   - Both cohorts have a 2:1 male-to-female ratio, reflecting Parkinson's epidemiological prevalence but requiring stratified performance checks across sexes.

---

## 5. Regulatory & Ethical Disclaimer

> [!CAUTION]
> **Academic Prototype Notice**  
> This dataset card and associated software models are strictly developed for academic research and educational exploration. They have not been cleared by regulatory bodies (e.g., FDA, CE-IVD) and must NOT be used as a medical diagnostic device or clinical decision support system.

