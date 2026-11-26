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
   > [!IMPORTANT]
   > **Methodological Framing: Persistence as an Information-Advantaged Ceiling, Not a Competitor**  
   > In clinical practice, persistence represents an *information-advantaged upper performance bound (ceiling)* rather than a deployable telemonitoring model. It assumes continuous access to recent in-person physical motor assessments by a neurologist. However, the core clinical goal of voice telemonitoring is to assess motor impairment *without* requiring the patient to visit a clinic. When evaluating on a newly diagnosed patient without prior physical UPDRS exams, the model must predict strictly from acoustic features.
3. **Subject Linear Extrapolation:**
   Extrapolates the patient's individual linear trend computed from visits prior to $k$:
   $$\hat{y}_{i,k}^{(\text{extrap})} = \hat{\alpha}_{i, 1:k-1} + \hat{\beta}_{i, 1:k-1} t_{i,k}$$
4. **Regularized Linear Models (Ridge & ElasticNet):**
   Standardized penalised linear regression with cross-validated hyperparameter tuning.
5. **Linear Mixed-Effects Model (LMM):**
   Formulated with fixed effects for voice biomarkers and patient covariates, alongside random intercepts and random slopes for elapsed time per subject:
   $$y_{i,k} = \mathbf{x}_{i,k}^\top \boldsymbol{\beta} + \gamma_{0,i} + \gamma_{1,i} t_{i,k} + \epsilon_{i,k}, \quad \begin{bmatrix} \gamma_{0,i} \\ \gamma_{1,i} \end{bmatrix} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$$
   *Behavior on Unseen Test Subjects:* In subject-wise cross-validation, subject-specific random intercepts $\gamma_{0,i}$ and slopes $\gamma_{1,i}$ cannot be inferred for novel subjects. Predictions therefore use population fixed effects only. On this cohort, fold-mean MAE is $7.111 \pm 0.760$, RMSE is $8.240 \pm 0.519$, $R^2=-0.175$, and Spearman $\rho=0.165$. MAE is close to the training-mean baseline, but the metrics do not equal the mean baseline. This is a population fixed-effect comparison, not a personalized LMM result.

---

## 6. Personalised Progression Setup ($\Delta \text{motor\_UPDRS}$)

To eliminate inter-individual baseline severity offsets and focus directly on relative longitudinal deterioration, we define the **Personalised Progression** objective:
$$\Delta y_{i,k}^{(\text{prog})} = y_{i,k} - y_{i,\text{base}}$$
where $y_{i,\text{base}}$ is the subject's mean `motor_UPDRS` established during their initial week of monitoring ($t_{i,j} \le t_{i,1} + 7.0$).

### 6.1 Feature Representations
Predictive inputs are restricted to intra-subject relative changes and temporal rate metrics:
1. **Biomarker Baseline Deviations ($\Delta \mathbf{x}_{i,k}^{(\text{base})}$):** Difference between current voice biomarkers and the subject's initial week baseline average (16 features).
2. **Cumulative Biomarker Slopes ($\boldsymbol{\beta}_{i,k}^{(\text{sofar})}$):** Historical ordinary least squares slope of each biomarker up to time $t_{i,k}$ (16 features).
3. **Elapsed Duration ($\Delta t_{i,k}^{(\text{base})}$):** Elapsed days since the subject's baseline week ($t_{i,k} - t_{i,\text{base}}$) (1 feature).

### 6.2 Baseline Competitors
- **Zero-Change Baseline:** Assumes motor impairment remains constant at the subject's baseline state: $\Delta \hat{y}_{i,k} = 0.0$.
- **Per-Subject Linear Trend:** Fits an OLS trend to the patient's prior baseline-relative observations: $\Delta \hat{y}_{i,k} = \hat{\beta}_i \cdot \Delta t_{i,k}^{(\text{base})}$.
- **Machine Learning Ensembles:** Ridge Regression, Random Forest, and LightGBM evaluated via 5-fold Subject-Wise GroupKFold.

---

## 7. Feature Ablation: Voice Trajectory vs. Elapsed Time

To rigorously evaluate whether vocal biomarkers provide actionable progression signal beyond the simple passage of time, we perform a three-way feature ablation across two distinct experimental designs:

### 7.1 Personalised Progression Ablation ($\Delta\text{UPDRS}$ on Full Interpolated Cohort)
1. **Time-Only:** $\Delta t_{i,k}^{(\text{base})}$ alone (1 feature, MAE: 2.767).
2. **Voice-Only:** Baseline deviations $\Delta \mathbf{x}_{i,k}^{(\text{base})}$ and cumulative slopes $\boldsymbol{\beta}_{i,k}^{(\text{sofar})}$ (32 features, MAE: 2.852).
3. **Voice + Time:** Full composite feature space (33 features, MAE: 2.809).

### 7.2 Real In-Clinic Visits Ablation (Months 0, 3, 6 — No Label Interpolation)
Because the daily telemonitoring targets were created via piecewise-linear interpolation between in-clinic visits at Day 0, Day ~90, and Day ~180, time alone is collinear with the interpolated ramp. To eliminate this confound, we restrict evaluation to actual physical clinic visits:
- **All Phonations on Visit Days ($N=745$):** Time-Only MAE 7.945 ($r = -0.018$); Voice-Only MAE 7.491 ($r = 0.061$, 95% CI: $[-0.119, 0.235]$); Voice+Time MAE 7.428 ($r = 0.078$, 95% CI: $[-0.087, 0.254]$).
- **Single Phonation per Milestone ($N=126$):** Time-Only MAE 7.513 ($r = -0.111$); Voice-Only MAE 7.554 ($r = 0.044$, 95% CI: $[-0.169, 0.274]$); Voice+Time MAE 7.565 ($r = 0.045$, 95% CI: $[-0.164, 0.273]$).

Across all configurations, cross-subject Pearson correlation for voice models remains $<0.08$ with confidence intervals crossing zero. This confirms that without individual patient baseline calibration, population voice models cannot estimate motor severity in unseen subjects. See `reports/figures/real_vs_interpolated_updrs.png` for patient trajectories.

---

## 8. Uncertainty Quantification: Subject-Grouped Conformal Prediction

Standard quantile gradient boosting assumes independent and identically distributed (i.i.d.) test instances. In clinical cohorts, strong inter-subject covariate shift causes standard quantile trees to underperform (achieving only $44.3\%$ empirical coverage on held-out subjects against a nominal $90\%$ target).

To solve this, we implement **Subject-Grouped Conformal Prediction**:

### 8.1 Grouped Calibration Split
In each outer cross-validation fold $m$, the training subjects $\mathcal{S}_{\text{train}}$ are partitioned into:
- Model Fitting Set: $\mathcal{S}_{\text{fit}}$ ($80\%$ of training subjects).
- Calibration Set: $\mathcal{S}_{\text{calib}}$ ($20\%$ of training subjects).

### 8.2 Non-Conformity Scoring & Finite-Sample Correction
A point predictor $\hat{f}$ is fit on all recordings from subjects in $\mathcal{S}_{\text{fit}}$. Absolute non-conformity residuals are computed across all $n_{\text{calib}}$ recordings belonging to the held-out calibration subjects:
$$R_j = |y_j - \hat{f}(\mathbf{x}_j)|, \quad \forall j \in \mathcal{S}_{\text{calib}}$$

For nominal confidence level $1 - \alpha = 0.90$, the conformal margin $q_{1-\alpha}$ is defined as the finite-sample adjusted empirical quantile:
$$p = \min\left(1.0, \frac{\lceil (n_{\text{calib}} + 1)(1 - \alpha) \rceil}{n_{\text{calib}}}\right)$$
$$q_{1-\alpha} = \text{Quantile}(\{ R_j \}_{j=1}^{n_{\text{calib}}}, p)$$

### 8.3 Guaranteed Symmetric Prediction Interval
For any test phonation $\mathbf{x}_{\text{test}}$ from an unseen test subject $\mathcal{S}_{\text{test}}$, the calibrated prediction interval is:
$$\mathcal{C}(\mathbf{x}_{\text{test}}) = \left[ \hat{f}(\mathbf{x}_{\text{test}}) - q_{1-\alpha}, \; \hat{f}(\mathbf{x}_{\text{test}}) + q_{1-\alpha} \right]$$
This guarantees valid empirical coverage on held-out subjects without distribution assumptions.

---

## 9. Explainability & Cross-Fold Stability Analysis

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

---

## 10. Glottal Pulse Extraction & Pre-Inference Audio Quality Audit

### 10.1 Cycle-by-Cycle Glottal Pulse Detection
To inspect vocal fold dynamics beyond summary statistics, instantaneous glottal pulse closure events $\{t_k\}_{k=1}^K$ are located via Praat's periodic cross-correlation algorithm:
$$r_x(\tau) = \frac{\int x(t) x(t+\tau) \, dt}{\sqrt{\int x^2(t) \, dt \int x^2(t+\tau) \, dt}}$$
The cycle period track and peak amplitude track are given by:
$$T_k = t_k - t_{k-1}, \quad A_k = \max_{t \in [t_{k-1}, t_k]} |s(t)|$$

### 10.2 Pre-Inference Automated Audio Quality Filtering
Incoming phonations must pass automated quality gating before predictive inference:
1. **Sampling Rate Check:** Requires $f_s \ge 22,050\text{ Hz}$ (warns if $< 22.05\text{ kHz}$, rejects if $< 16\text{ kHz}$).
2. **Acoustic SNR:** Harmonics-to-Noise Ratio (HNR in dB) measured via cross-correlation harmonicity. Requires $\text{SNR} \ge 12.0\text{ dB}$.
3. **Dynamic Range Clipping:** Fraction of samples where $|s(t)| \ge 0.999 \cdot \max |s(t)|$ must not exceed $0.5\%$.
4. **Voiced Fraction:** Fraction of periodic voiced frames over total duration must exceed $60\%$.
5. **Duration:** Optimal duration $3.0 \le \Delta t \le 5.0$ seconds (rejects if $< 0.8\text{ s}$ or $> 15.0\text{ s}$).

---

## 11. Extended Cepstral Biomarkers: CPPS & Mel-Frequency Cepstral Coefficients

Track B's 16 base features are Praat/Parselmouth approximations of the MDVP feature set; they should not be described as direct MDVP instrument measurements. Track B audio extraction also incorporates:
1. **Cepstral Peak Prominence Smoothed (CPPS):**
   $$\text{CPPS} = 10 \log_{10} \left( \frac{\mathcal{C}(\text{quefrency}_{\text{peak}})}{\mathcal{C}_{\text{regression}}(\text{quefrency}_{\text{peak}})} \right)$$
   computed after running time-averaging (2 ms frames) and quefrency smoothing across the power cepstrogram.
2. **13 MFCCs and 13 Delta MFCCs:**
   Computed through 32 triangular filterbanks linearly spaced along the Mel frequency scale:
   $$m = 2595 \log_{10}(1 + f / 700)$$
   followed by Discrete Cosine Transform (DCT-II) and finite-difference delta trajectories:
   $$d_t = \frac{\sum_{n=1}^N n (c_{t+n} - c_{t-n})}{2 \sum_{n=1}^N n^2}$$

---

## 12. Robustness Simulation & Microphone Confounding

### 12.1 Systematic Acoustic Perturbation Testing
Acoustic stability is evaluated under 7 synthetic distortion regimes:
- Linear Gain: $s'(t) = s(t) \cdot 10^{\Delta G / 20}$ for $\Delta G \in \{-6\text{ dB}, +6\text{ dB}\}$.
- Bandlimiting: 8th-order Chebyshev bandpass filter restricting frequencies to $[300, 3400]\text{ Hz}$.
- Resampling: Sinc interpolation downsampling to $16\text{ kHz}$ and $8\text{ kHz}$.
- Additive Gaussian White Noise: Calibrated to target SNR ($20\text{ dB}$ and $12\text{ dB}$):
  $$\sigma_{\text{noise}} = \text{RMS}(s) \cdot 10^{-\text{SNR}_{\text{dB}} / 20}$$

### 12.2 Quantile Feature Harmonisation
To mitigate recording site domain shift between sound-booth ($\mathcal{D}_{\text{UCI}}$) and telehealth mobile audio ($\mathcal{D}_{\text{Figshare}}$), non-linear quantile alignment maps feature distributions to a reference Gaussian prior:
$$\tilde{x}_{i,j} = \Phi^{-1} \left( \frac{\text{Rank}(x_{i,j}) - 0.5}{N_{\text{source}}} \right)$$
where $\Phi^{-1}$ is the inverse standard normal cumulative distribution function.

---

## 13. Subject-Grouped Cross-Validation+ Prediction Intervals

We evaluate a subject-grouped CV+ variant. Within each outer training partition, subjects are split into four disjoint `GroupKFold` folds; this is not classical leave-one-subject-out Jackknife+:
1. Outer training subjects are partitioned into $K$ disjoint groups $\{\mathcal{G}_k\}_{k=1}^K$.
2. For each fold $k$, model $\hat{f}_{-k}$ is trained on subjects $\bigcup_{j \neq k} \mathcal{G}_j$, and out-of-fold non-conformity residuals are recorded:
   $$R_i = |y_i - \hat{f}_{-k(i)}(\mathbf{x}_i)|, \quad \forall i \in \mathcal{G}_k$$
3. For a novel query observation $\mathbf{x}$, the $(1-\alpha)$ cross-conformal prediction interval is:
   $$\hat{C}_{n,\alpha}(\mathbf{x}) = \left[ \text{Quantile}_{\alpha/2}\left( \{ \hat{f}_{-k(i)}(\mathbf{x}) - R_i \}_{i=1}^n \right), \; \text{Quantile}_{1 - \alpha/2}\left( \{ \hat{f}_{-k(i)}(\mathbf{x}) + R_i \}_{i=1}^n \right) \right]$$
The held-out subjects in each calibration fold are disjoint from that fold model's training subjects. Across the five outer evaluation folds, observed mean coverage is $98.53\%$, standard deviation $2.78\%$, minimum fold coverage $92.96\%$, and mean interval width $39.99$ UPDRS points. These are empirical results for this cohort and evaluation design, not a formal finite-sample guarantee.

> [!WARNING]
> **Clinical Utility Caveat:** The mean prediction interval width of **$39.99$ UPDRS points** on a 0–108 clinical motor scale is clinically uninformative for daily medication titration. This broad interval reflects the cohort's between-subject variation; any narrower personalized intervals require separate evaluation with patient-specific calibration.

---

## 14. Longitudinal Surveillance: CUSUM & Feature Drift

### 14.1 Two-Sided Tabular CUSUM Changepoint Detection
To distinguish true neurological progression from day-to-day voice variability, standardized observations $z_t = (x_t - \mu_0) / \sigma_0$ accumulate through recursive equations:
$$S_t^+ = \max(0, \, S_{t-1}^+ + z_t - k), \quad S_t^- = \max(0, \, S_{t-1}^- - z_t - k)$$
An alert is raised when $\max(S_t^+, S_t^-) \ge h$. Calibrated parameters ($k=0.5, h=4.0$) yield an empirical false-alarm rate (FAR) of **$4.8\%$** across the 42 telemonitoring subjects.

### 14.2 Population Stability Index (PSI)
Distributional divergence of incoming feature batches against training reference distributions is quantified via decile binning:
$$\text{PSI} = \sum_{b=1}^{10} (P_b - Q_b) \ln\left( \frac{P_b}{Q_b} \right)$$
where $P_b$ and $Q_b$ represent the sample fractions in bin $b$ for the reference cohort and novel test batch, respectively.

---

## 15. Edge Runtime Optimization & Embedded Validation (ONNX)

The LightGBM progression model is compiled to the Open Neural Network Exchange (ONNX opset 15) format:
- Evaluated via `onnxruntime.InferenceSession` under `CPUExecutionProvider`.
- Execution latency, throughput, and memory footprint are profiled using monotonic clock timers and `getrusage(RUSAGE_SELF)`.
- Numerical validity requires $\max |\hat{y}_{\text{native}} - \hat{y}_{\text{ONNX}}| \le 10^{-4}$ across validation batches.

