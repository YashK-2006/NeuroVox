# Methodological Framework: Time-Aware Explainable ML for Parkinson's Disease Voice Biomarkers

*This document provides the formal mathematical and experimental methods section for the NeuroVox project, formatted for direct adaptation into academic project reports, theses, or manuscripts.*

---

## 1. Problem Formulation & Task Definitions

Let the longitudinal voice telemonitoring cohort be denoted as $\mathcal{D} = \{ (s_i, t_{i,k}, \mathbf{x}_{i,k}, y_{i,k}) \}$, where $s_i \in \{1, \dots, N\}$ represents the subject identifier ($N = 42$), $t_{i,k} \in \mathbb{R}^+$ denotes the continuous observation time in days from study enrollment, $\mathbf{x}_{i,k} \in \mathbb{R}^d$ denotes the acoustic voice biomarker vector extracted from a sustained phonation of the vowel `/a/`, and $y_{i,k} \in \mathbb{R}^+$ represents the motor symptom severity score quantified by the motor Unified Parkinson's Disease Rating Scale (`motor_UPDRS`).

Observations for each subject $s_i$ are ordered chronologically: $t_{i,1} \le t_{i,2} \le \dots \le t_{i, n_i}$, where $n_i$ is the total number of phonations recorded by subject $s_i$.

We define three distinct predictive tasks:

### Task 1: Motor Severity Nowcasting (T1)
Given all vocal history up to and including the current observation at time $t_{i,k}$, predict current motor severity:
$$\hat{y}_{i,k} = f(\mathcal{H}_{i,k}), \quad \mathcal{H}_{i,k} = \{ (t_{i,j}, \mathbf{x}_{i,j}) \}_{j=1}^k$$

### Task 2: Longitudinal Change Forecasting (T2)
Predict the change in motor symptom severity over a future horizon $H$ (configured as $H = 28$ days with tolerance $\delta = 7$ days):
$$\Delta y_{i, k \to k+H} = y_{i, j^*} - y_{i, k}, \quad j^* = \arg\min_j |t_{i,j} - (t_{i,k} + H)| \quad \text{s.t.} \quad |t_{i,j} - (t_{i,k} + H)| \le \delta$$

### Task 3: Progression Velocity Classification (T3)
Classify subjects into rapid vs. slow/stable disease progressors based on their global longitudinal motor slope $\beta_i$:
$$\beta_i = \frac{\sum_{k=1}^{n_i} (t_{i,k} - \bar{t}_i)(y_{i,k} - \bar{y}_i)}{\sum_{k=1}^{n_i} (t_{i,k} - \bar{t}_i)^2}$$
$$c_i = \mathbb{I}(\beta_i \ge \theta_{\text{slope}})$$
where $\theta_{\text{slope}} = 0.05$ points/day.

---

## 2. Strictly Causal Time-Aware Feature Engineering

To prevent look-ahead bias and temporal leakage, all engineered features for an observation at time $t_{i,k}$ are computed exclusively from the historical set $\mathcal{H}_{i,k}$. Modifying or appending future records $t_{i,j} > t_{i,k}$ has zero mathematical influence on features computed at time $t_{i,k}$.

### 2.1 Causal Lag Features
For each base biomarker $x \in \mathbf{x}_{i,k}$, immediate temporal history is captured via lag-$m$ operators ($m \in \{1, 2\}$):
$$x_{i,k}^{(\text{lag-}m)} = x_{i, \max(1, k-m)}$$

### 2.2 Continuous-Time Rolling Statistics
Unlike fixed-frequency time series, telemonitoring visits occur at irregular continuous intervals. For past time window $W \in \{7, 14\}$ days, the active historical window slice is defined as:
$$\mathcal{W}_{i,k}(W) = \{ x_{i,j} \mid j \le k \text{ and } t_{i,k} - W \le t_{i,j} \le t_{i,k} \}$$
$$\mu_{i,k}(W) = \frac{1}{|\mathcal{W}_{i,k}(W)|} \sum_{x \in \mathcal{W}_{i,k}(W)} x, \quad \sigma_{i,k}(W) = \sqrt{\frac{1}{\max(1, |\mathcal{W}_{i,k}(W)| - 1)} \sum_{x \in \mathcal{W}_{i,k}(W)} (x - \mu_{i,k}(W))^2}$$

### 2.3 Intra-Subject Baseline Deviation
To normalize against inter-subject anatomical differences in baseline pitch and vocal tract geometry, each biomarker is compared against the subject's initial baseline state:
$$\Delta x_{i,k}^{(\text{base})} = x_{i,k} - \bar{x}_{i, \text{base}}$$
where $\bar{x}_{i, \text{base}}$ is the cumulative average of phonations recorded during the subject's initial week: $t_{i,j} \le \min(t_{i,k}, t_{i,1} + 7.0)$.

### 2.4 Cumulative Rate of Change (OLS Slope So Far)
The historical rate of change up to the current observation is computed as the online ordinary least squares slope:
$$\beta_{i,k}^{(\text{sofar})} = \begin{cases} \frac{\sum_{j=1}^k (t_{i,j} - \bar{t}_{1:k})(x_{i,j} - \bar{x}_{1:k})}{\sum_{j=1}^k (t_{i,j} - \bar{t}_{1:k})^2}, & \text{if } k \ge 2 \text{ and } \text{Var}(t_{1:k}) > 10^{-9} \\ 0.0, & \text{otherwise} \end{cases}$$

---

## 3. Acoustic Signal Processing Pipeline

For both raw audio screening (Track B) and telemonitoring ingestion, acoustic voice features are extracted using Praat / Parselmouth:
1. **Onset/Offset Trimming:** Trimming $0.20$ seconds from the beginning and end of each waveform eliminates transient acoustic artifacts caused by microphone handling and phonation onset irregularities.
2. **Intensity Normalization:** The trimmed audio is scaled to a standard SPL intensity of $70.0$ dB SPL:
   $$s_{\text{norm}}(t) = s(t) \cdot 10^{\frac{70 - \text{Intensity}_{\text{dB}}}{20}}$$
   ensuring that quiet versus loud microphones are not penalised.
3. **Pitch & Periodicity Tracking:** Fundamental frequency $F_0$ is tracked using autocorrelation over the range $[75, 500]$ Hz. If voiced frames account for fewer than 5 pitch points, the sample is rejected.
4. **16-Feature Extraction:** Extracted biomarkers include:
   - Pitch: $F_0$ Mean, $F_{\text{hi}}$, $F_{\text{lo}}$.
   - Jitter (frequency perturbation): Local Jitter (%), Absolute Jitter ($\mu$s), RAP, PPQ5, DDP ($3 \times \text{RAP}$).
   - Shimmer (amplitude perturbation): Local Shimmer, Shimmer (dB), APQ3, APQ5, APQ11, DDA ($3 \times \text{APQ3}$).
   - Harmonicity: Mean Harmonic-to-Noise Ratio (HNR) and Noise-to-Harmonics Ratio (NHR = $10^{-\text{HNR}/10}$).

---

## 4. Strict Validation Architectures

### 4.1 Subject-Wise GroupKFold Cross-Validation
To eliminate subject leakage, all data splits are grouped strictly by `subject#`. In a 5-fold scheme:
$$\mathcal{S} = \bigcup_{m=1}^5 \mathcal{S}_m, \quad \mathcal{S}_a \cap \mathcal{S}_b = \emptyset \quad \forall a \ne b$$
In fold $m$, all recordings from subjects in $\mathcal{S}_m$ are reserved for testing, while the model is trained exclusively on recordings from $\mathcal{S} \setminus \mathcal{S}_m$.

### 4.2 Temporal Forward-Chaining with Held-Out Subjects
To test prospective real-world deployment, the dataset is split temporally:
- Training Split: Observations from $80\%$ of subjects with $t \le 90$ days.
- Testing Split: Observations from the remaining $20\%$ held-out subjects with $t > 90$ days.

---

## 5. Clinical & Statistical Baselines

To benchmark machine learning ensembles against clinically established standards, five baselines are implemented:

1. **Global Training Mean:**
   $$\hat{y}_{i,k}^{(\text{mean})} = \frac{1}{|\mathcal{D}_{\text{train}}|} \sum_{(j,l) \in \mathcal{D}_{\text{train}}} y_{j,l}$$
2. **Persistence Baseline (Last Known UPDRS):**
   $$\hat{y}_{i,k}^{(\text{persist})} = \begin{cases} y_{i, k-1}, & \text{if } k > 1 \\ \bar{y}_{\text{train}}, & \text{if } k = 1 \end{cases}$$
3. **Subject Linear Extrapolation:**
   Extrapolates the patient's individual linear trend computed from visits prior to $k$:
   $$\hat{y}_{i,k}^{(\text{extrap})} = \hat{\alpha}_{i, 1:k-1} + \hat{\beta}_{i, 1:k-1} t_{i,k}$$
4. **Regularized Linear Models (Ridge & ElasticNet):**
   Standardized penalised linear regression with cross-validated hyperparameter tuning.
5. **Linear Mixed-Effects Model (LMM):**
   Formulated with fixed effects for voice biomarkers and patient covariates, alongside random intercepts and random slopes for elapsed time per subject:
   $$y_{i,k} = \mathbf{x}_{i,k}^\top \boldsymbol{\beta} + \gamma_{0,i} + \gamma_{1,i} t_{i,k} + \epsilon_{i,k}, \quad \begin{bmatrix} \gamma_{0,i} \\ \gamma_{1,i} \end{bmatrix} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$$
   For unseen test subjects, predictions use population fixed effects $\mathbf{x}_{\text{test}}^\top \hat{\boldsymbol{\beta}}$.

---

## 6. Uncertainty Quantification: Quantile Gradient Boosting

Point predictions are augmented with $90\%$ prediction intervals $[q_{0.05}, q_{0.95}]$ using Quantile Gradient Boosted Trees trained with the pinball (asymmetric Laplace) loss function:
$$\mathcal{L}_\alpha(y, \hat{y}) = \max(\alpha (y - \hat{y}), (1 - \alpha)(\hat{y} - y))$$
Empirical coverage is verified as the fraction of test instances satisfying:
$$\text{Coverage}_{90} = \frac{1}{M} \sum_{j=1}^M \mathbb{I}(q_{0.05}(x_j) \le y_j \le q_{0.95}(x_j))$$

---

## 7. Explainability & Cross-Fold Stability Analysis

### 7.1 TreeExplainer Attribution
Local feature attributions are computed via Tree SHAP, satisfying local accuracy, missingness, and consistency:
$$f(\mathbf{x}) = \phi_0 + \sum_{j=1}^D \phi_j(\mathbf{x})$$

### 7.2 Biomarker-Level & Temporal Aggregation
To isolate clinical insights, SHAP values are aggregated:
1. **By Base Biomarker $B$:**
   $$\Phi(B) = \sum_{f \in \text{manifestations}(B)} \frac{1}{M} \sum_{i=1}^M |\phi_f(\mathbf{x}_i)|$$
2. **By Temporal Representation Type $T$:**
   $$\Psi(T) = \sum_{f \in \text{group}(T)} \frac{1}{M} \sum_{i=1}^M |\phi_f(\mathbf{x}_i)|$$

### 7.3 SHAP Ranking Stability
Stability of feature importance rankings across cross-validation folds is quantified using pairwise Spearman rank correlation $\rho_s$ and Kendall rank correlation $\tau$:
$$\bar{\rho}_s = \frac{2}{K(K-1)} \sum_{a < b} \rho(\mathbf{r}_a, \mathbf{r}_b)$$
where $\mathbf{r}_m$ is the feature rank vector generated on fold $m$.
