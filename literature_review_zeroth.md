# Literature Review & Research Gap Analysis (Review-0)
## Time-Aware Explainable Machine Learning for Predicting Motor Symptom Progression in Early Parkinson's Disease Using Voice Biomarkers

**Academic Institution:** SRM Institute of Science and Technology, Kattankulathur  
**Department:** Electronics and Communication Engineering  
**Course:** Major Project (Project Review-0: Formative Planning Phase)  
**Supervisor:** Dr. R. Srinath, Assistant Professor, Department of ECE  

**Student Team:**
- **GVS Keerthana** (Reg No: RA2311004010373)
- **K Yash Karthik** (Reg No: RA2311004010386)
- **P Bala Pramod** (Reg No: RA2311004010403)

---

## 1. Executive Summary & Review-0 Purpose

This document constitutes the foundational Literature Review and Research Gap Analysis for **Project Review-0**. The primary mandate of Review-0 is to establish the scientific justification, examine current state-of-the-art benchmarks, identify unresolved engineering and clinical gaps in contemporary research, and delineate the technical architecture planned for implementation across the major project lifecycle.

To establish a timely and rigorous foundation, this review conducts a deep-dive critical analysis restricted specifically to **five seminal papers published in 2024–2025**, comprising:
1. Two up-to-the-minute comprehensive systematic reviews (one published in *Discover Artificial Intelligence* [Springer, March 2025] and one in *Bioengineering* [MDPI, November 2025] surveying 69 studies);
2. A high-impact study from *IEEE Journal of Biomedical and Health Informatics* (July 2025) introducing Speech Foundation Models (Wav2Vec 2.0, Whisper, SeamlessM4T) for early PD detection;
3. A multi-institutional study (USC & UC Irvine, 2025) on cross-corpus domain adaptation and generalizable speech representations;
4. A longitudinal investigation (UT Dallas, Duke & Zhejiang University, 2025) comparing statistical and neural mixed-effects models on telemonitoring cohorts.

By deconstructing the methodologies, empirical findings, and stated limitations of these five papers, we demonstrate that while machine learning applied to phonation has achieved high nominal accuracy in static, controlled environments, **five critical research gaps** prevent translation into clinical practice. We map each identified gap to our proposed technical solutions, outlining the system architecture and phased engineering roadmap to be realized by the final project review.

---

## 2. In-Depth Analysis of the Five Flagship Papers (2024–2025)

```
+--------------------------------------------------------------------------------------------------------------------------+
|                                    THE 2024-2025 RESEARCH LANDSCAPE ANALYSED AT REVIEW-0                                 |
+------------------------------------------------------+-------------------------------------------------------------------+
| Paper 1: Dao et al. (IEEE JBHI, July 2025)           | Speech Foundation Models (Wav2Vec2, Whisper, SeamlessM4T) on     |
|                                                      | ICEBERG cohort (148 PD, 99 HC). High AUC (91.35%) but 1.5B params |
|                                                      | black box, static binary classification only, GPU bound.          |
+------------------------------------------------------+-------------------------------------------------------------------+
| Paper 2: Rabie & Akhloufi (Discover AI, March 2025)  | Comprehensive Review of ML/DL in PD detection. Identifies rampant |
|                                                      | >99% inflated claims, subject leakage, lack of explainability,    |
|                                                      | and collapse of telemonitoring models (DBN+ANFIS AUC 54.4%).      |
+------------------------------------------------------+-------------------------------------------------------------------+
| Paper 3: Siniukov et al. (USC / UCI, 2025)           | Cross-corpus domain adaptation with HuBERT + DAPT + DAT.          |
|                                                      | 92.1% Spec, 91.2% Sens across languages. Explicitly omits symptom |
|                                                      | severity and progression; acknowledges uninterpretable features.   |
+------------------------------------------------------+-------------------------------------------------------------------+
| Paper 4: Tong et al. (UT Dallas / Duke, 2025)        | Longitudinal progression modeling on Oxford Telemonitoring.       |
|                                                      | GAMM (MAE 2.00) vs Neural Mixed Effects (MAE 8.18). Highlights    |
|                                                      | neural overfitting, lack of feature selection, unbuilt edge vision|
+------------------------------------------------------+-------------------------------------------------------------------+
| Paper 5: Sedigh Malekroodi et al. (Bioeng., Nov 2025)| PRISMA Systematic Review of 69 studies (2020-2025). Reveals 70%   |
|                                                      | internal-only splits, <15% external tests, pervasive SMOTE bias,  |
|                                                      | saturation of binary screening, and absence of quality gating.    |
+------------------------------------------------------+-------------------------------------------------------------------+
```

---

### 2.1. Paper 1: Detection of Early Parkinson’s Disease by Leveraging Speech Foundation Models

- **Authors:** Quang Dao, Laetitia Jeancolas, Graziella Mangone, Sara Sambin, Alizé Chalançon, Manon Gomes, Stéphane Lehéricy, Jean-Christophe Corvol, Marie Vidailhet, Isabelle Arnulf, Dijana Petrovska Delacrétaz, and Mounîm A. El-Yacoubi.
- **Venue & Date:** *IEEE Journal of Biomedical and Health Informatics (JBHI)*, Vol. 29, No. 7, pp. 5181–5192, July 2025.
- **Institutional Context:** Sorbonne Université, Paris Brain Institute (ICM), Télécom SudParis, AP-HP Pitié-Salpêtrière Hospital, Paris, France.

#### Methodology & Findings
The authors investigated three state-of-the-art speech foundation models—**wav2vec 2.0 Large** (317M parameters, pretrained on 53 languages), **Whisper Large V3** (1.5 billion parameters, encoder-decoder trained on 680,000 hours), and **SeamlessM4T V2 Large** (w2v-BERT 2.0 speech encoder pretrained on 4.5 million hours)—to detect early Parkinson's disease from sustained vowels and sentence reading tasks. Evaluated on the French **ICEBERG** clinical cohort (148 PD patients, 99 healthy controls, and 29 isolated REM Sleep Behavior Disorder [iRBD] subjects), the models were evaluated under two regimes: (1) feature extractors feeding a Support Vector Machine (SVM), and (2) end-to-end fine-tuning.

Fine-tuned Whisper Large V3 achieved a state-of-the-art AUROC of **91.35%** on the ICEBERG dataset, outperforming classical handcrafted acoustic features and showing moderate correlation with striatal dopamine transporter binding ratios ($R^2 = 0.28$ with DaTscan).

#### Critical Research Gaps Identified
1. **Excessive Computational Footprint Precluding Edge Telemonitoring:** Whisper Large V3 contains $\approx 1.5$ billion parameters, and wav2vec 2.0 Large contains $\approx 317$ million parameters. Inference demands high-end datacenter GPUs (NVIDIA A100/V100) with gigabytes of VRAM. The authors acknowledge that the model cannot run on low-power edge microcontrollers, smartphones, or remote telemonitoring hardware (e.g., Raspberry Pi), restricting use to centralized hospital servers.
2. **Relegation of Longitudinal Progression Tracking to Future Work:** The study is strictly confined to cross-sectional, binary classification (PD vs. Healthy Controls). Although the ICEBERG study collected monthly longitudinal telephonic recordings over several years, the authors explicitly relegated continuous symptom progression and stratification to future work:
   > *"In addition to hospital recordings used in this work, the ICEBERG dataset contains telephonic recordings collected each month that we could harness them not only for PD detection but also for stratification and disease progress prediction... one of the key phases we are investigating is the preprocessing stage..."* (Dao et al., Section IV, p. 5189).
3. **Biomechanical Opacity of Latent Embeddings ("Black Box"):** Predictions rely on 1024-dimensional continuous latent representations extracted from intermediate Transformer layers. These features lack any physiological or biomechanical grounding. Clinicians cannot ascertain whether the classification is driven by vocal fold tremor, mucosal wave irregularity, incomplete glottal closure, or incidental phonetic artifacts, creating a severe regulatory and clinical trust barrier.
4. **Vulnerability to Acoustic Channel Variance and Uncontrolled Noise:** Dao et al. performed acquisitions in quiet clinical sound booths. When considering real-world home or telephone recordings (8 kHz bandwidth), the authors noted that foundation models suffer severe representation degradation, speculating on the future need for complex Generative Adversarial Networks (GANs) or Wiener denoising filters to stabilize representations.
5. **Absence of Calibrated Uncertainty Quantification:** Outputs are deterministic softmax/sigmoid probability scores without confidence intervals or error bounds. Clinicians receive no formal guarantee regarding prediction reliability on borderline or out-of-distribution phonations.

---

### 2.2. Paper 2: A Review of Machine Learning and Deep Learning for Parkinson’s Disease Detection

- **Authors:** Hajar Rabie and Moulay A. Akhloufi.
- **Venue & Date:** *Discover Artificial Intelligence* (Springer Nature), Vol. 5, Article 24, pp. 1–17, Published March 2025.
- **Institutional Context:** Perception, Robotics, and Intelligent Machines (PRIME) Laboratory, Department of Computer Science, Université de Moncton, Canada.

#### Methodology & Findings
Rabie and Akhloufi conducted a comprehensive survey reviewing the application of classical machine learning (SVM, Random Forest, XGBoost) and deep learning architectures (AlexNet, VGG19, ResNet, CNN-LSTM, Deep Belief Networks, ANFIS) across diverse modalities: acoustic phonation, gait dynamics, handwritten kinematics, EEG signals, and SPECT/DaTSCAN neuroimaging.

The authors surveyed reported accuracies ranging from 86.4% to 99.7% across published benchmarks. However, they provided a critical comparative analysis across datasets, revealing extreme disparities between reported laboratory metrics and practical telemonitoring utility.

#### Critical Research Gaps Identified
1. **The Telemonitoring Reality Gap (Inflated Laboratory vs. Poor Telemonitoring Accuracy):** In their cross-dataset analysis (Table 5, p. 13), the authors highlight a stark paradox: while deep models on small, segmented laboratory datasets report near-perfect accuracies (e.g., AlexNet on PC-GITA: 99.70%; XGBoost on UCI 195-sample: 96.01%), models deployed on real-world longitudinal telemonitoring data collapse catastrophically. Specifically, on the **Parkinsons Telemonitoring** dataset, a Deep Belief Network + ANFIS architecture achieved an AUROC of only **54.40%**—barely better than random guessing.
2. **Methodological Leakage and Pooling Pitfalls:** The authors point out that many high-accuracy studies pool multiple voice tokens (e.g., three sustained /a/ repetitions per subject) and randomly split records into train/test folds without subject-level grouping. This leaks identity, acoustic channel characteristics, and pitch baselines into the test set, creating heavily overoptimistic diagnostic performance that fails completely on unseen individuals.
3. **Clinical Mistrust Due to Model Opacity (The XAI Deficit):** Rabie and Akhloufi emphasize that deep learning models remain largely opaque black boxes:
   > *"Another challenge is the ambiguity in the decision-making of DL models. This is very important in the field of healthcare to promote the application of these models in real data by medical practitioners and patients. The employment of Explainable AI (XAI) will ensure confidence in the use of ML and DL algorithms in healthcare."* (Rabie & Akhloufi, Section 6, p. 12).
4. **Dominance of Binary Screening Over Continuous Severity Tracking:** Out of dozens of acoustic studies reviewed, over 95% focus exclusively on binary screening (PD vs. Healthy). The clinically critical challenge—tracking longitudinal motor deterioration (motor_UPDRS) to inform medication titration and neuroprotective therapy—remains almost entirely unaddressed in voice literature.

---

### 2.3. Paper 3: Towards a Generalizable Speech Marker for Parkinson’s Disease Diagnosis

- **Authors:** Maksim Siniukov, Ellie Xing, Sanaz Attaripour Isfahani, and Mohammad Soleymani.
- **Venue & Date:** Research Preprint / Multi-Institutional Study, USC Institute for Creative Technologies & UC Irvine School of Medicine, Released late 2024 / Indexed 2025.
- **Institutional Context:** Institute for Creative Technologies, Department of Computer Science, University of Southern California (USC), and School of Medicine, University of California Irvine (UCI), USA.

#### Methodology & Findings
Addressing the notorious failure of speech classifiers to generalize across different acoustic recording setups and languages, Siniukov et al. proposed a self-supervised domain adaptation framework. They utilized **HuBERT** (Hidden-Unit BERT) initialized on 960 hours of LibriSpeech, conducted **Domain-Adaptive Pre-Training (DAPT)** on 2,143 hours of unlabelled elderly speech from the Age-VoxCeleb and mPower datasets, and integrated **Domain Adversarial Training (DAT)** with a gradient reversal layer to strip language- and channel-specific cues.

Evaluated across four multilingual clinical databases—**PC-GITA** (Spanish), **NeuroVoz** (Spanish), **ItalianPVS** (Italian), and **MDVR-KCL** (English)—the model achieved an average specificity of **92.1%** and sensitivity of **91.2%**, significantly outperforming unadapted foundation models.

#### Critical Research Gaps Identified
1. **Explicit Omission of Symptom Severity and Disease Progression:** The authors explicitly identify the inability to track continuous symptom progression as a primary limitation:
   > *"Second, the model does not assess symptom severity, which is crucial for tracking disease progression and tailoring treatment strategies in PD."* (Siniukov et al., Section 3, p. 10).
   The system only yields a binary classification label, offering no insight into the patient's functional motor impairment score (motor_UPDRS).
2. **Explicit Acknowledgment of Uninterpretable Feature Representations:** Siniukov et al. explicitly note that neural domain adaptation destroys clinical interpretability:
   > *"Unlike previous studies that analyzed phonation or articulation patterns [54], it remains unclear which specific speech features are identified as markers of PD by the model, which limits its interpretability for clinicians. Future work should prioritize building clinically interpretable outputs, such as identifying speech biomarkers linked to disease pathology or progression, to increase the tool's utility in practice."* (Siniukov et al., Section 3, p. 10).
3. **Prohibitive Compute Overhead and Data Hunger:** Pretraining HuBERT with domain adversarial heads requires high-performance cluster computing (USC HPC cluster). Deploying such multi-stage pipelines on embedded hardware or within localized clinical software is computationally unfeasible.
4. **Subjective Ground-Truth Label Noise:** The authors note that clinical UPDRS scores possess moderate inter-rater subjectivity (Cohen’s $\kappa \approx 0.65-0.75$), emphasizing that models trained without uncertainty calibration risk overconfidently propagating clinical annotation noise.

---

### 2.4. Paper 4: Predicting Parkinson’s Disease Progression Using Statistical and Neural Mixed Effects Models: A Comparative Study on Longitudinal Biomarkers

- **Authors:** Ran Tong, Lanruo Wang, Tong Wang, and Wei Yan.
- **Venue & Date:** Comparative Longitudinal Benchmark Study, UT Dallas Department of Mathematical Sciences, Jindal School of Management, Duke University, and Zhejiang University School of Medicine, 2025.
- **Institutional Context:** University of Texas at Dallas (UTD), Duke University, and 2nd Affiliated Hospital of Zhejiang University, China.

#### Methodology & Findings
Tong et al. directly tackled the longitudinal progression tracking problem using the Oxford **Parkinson's Telemonitoring** dataset (42 early-stage PD subjects monitored remotely over 6 months, 5,875 voice recordings). They conducted a systematic benchmark comparing classical statistical mixed models against modern deep learning extensions:
1. **Linear Mixed-Effects Models (LMM)** with random intercepts and slopes;
2. **Generalized Additive Mixed Models (GAMM)** with cubic regression splines for non-linear temporal trajectories;
3. **Generalized Neural Network Mixed Models (GNMM)** (1-layer and 2-layer);
4. **Neural Mixed Effects (NME-MLP)** models parameterizing subject-specific weights;
5. Standard feedforward Artificial Neural Networks (ANN) without random effects.

#### Critical Research Gaps Identified
1. **Catastrophic Failure of Complex Neural Architectures on Longitudinal Telemonitoring:** In their empirical evaluation (Table 6, p. 18), Tong et al. uncovered a profound result: **simpler statistical models dramatically outperformed deep neural networks**:

$$\begin{array}{|l|c|c|}
\hline
\textbf{Model Architecture} & \textbf{Mean Squared Error (MSE)} & \textbf{Mean Absolute Error (MAE)} \\
\hline
\text{Generalized Additive Mixed Model (GAMM)} & \mathbf{6.56} & \mathbf{2.00} \\
\text{Linear Mixed-Effects Model (LMM)} & 7.70 & 2.25 \\
\text{1-Layer GNMM (Neural Mixed Model)} & 96.82 & 6.96 \\
\text{2-Layer GNMM} & 106.09 & 7.56 \\
\text{Neural Mixed Effects (NME-MLP)} & 103.41 & 8.18 \\
\text{Standard Feedforward ANN (No Random Effects)} & 114.20 & 8.47 \\
\hline
\end{array}$$

   The authors observed that deep neural models overfit catastrophically ($MSE > 96$, $MAE > 6.96-8.47$), concluding:
   > *"In contrast, the deep learning models... performed substantially worse... While these architectures are expressive, their complexity and lack of explicit structure for within-subject correlation hinder their predictive accuracy in settings like ours."* (Tong et al., Section 4, p. 18).
2. **Complete Absence of Principled Variable Selection Mechanisms:** Tong et al. explicitly identified the lack of an automated feature selection strategy as a severe flaw:
   > *"Another key limitation of the current neural approaches is their lack of an explicit variable-selection mechanism. Neither the GNMM nor the NME-MLP papers explain how to decide which acoustic features should enter the model or how to discard variables that do not carry predictive information. In our experiments we chose the input set by trial and error, which is slow and can leave many irrelevant predictors in the network. Retaining uninformative variables inflates estimation variance, hides the contribution of important features, and complicates clinical interpretation."* (Tong et al., Section 5, p. 18).
3. **Non-Causal Evaluation Protocol (Single Last Time Point):** The evaluation setup in Tong et al. evaluated models exclusively on each patient's single last time point (42 observations in total) while training on all previous observations. This setup does not test causal rolling forecasts across multi-week horizons (e.g., predicting symptom severity 28 days into the future) and does not evaluate out-of-sample subject generalisation for newly diagnosed patients.
4. **Point Estimates Without Calibrated Confidence Bounds:** The models produce purely deterministic point estimates of UPDRS without statistical coverage guarantees, offering clinicians no bound on risk.
5. **The Unbuilt Telemedicine Vision:** In Section 5 (p. 19), Tong et al. outline a theoretical telemedicine workflow comprising edge feature extraction on low-cost microphones/smartphones, secure transmission, near-real-time progression tracking, and automated clinician alerts for sustained upward trends. However, this system was **completely unbuilt and left as conceptual future work**.

---

### 2.5. Paper 5: Voice-Based Detection of Parkinson’s Disease Using Machine and Deep Learning Approaches: A Systematic Review

- **Authors:** Hadi Sedigh Malekroodi, Byeong-il Lee, and Myunggi Yi.
- **Venue & Date:** *Bioengineering* (MDPI), Vol. 12, Article 1279, pp. 1–29, Published November 20, 2025.
- **Institutional Context:** Industry 4.0 Convergence Bionics Engineering and Digital Healthcare Research Center, Pukyong National University, Busan, Republic of Korea.

#### Methodology & Findings
Sedigh Malekroodi et al. performed a PRISMA-compliant systematic review of **69 studies published between 2020 and September 2025** across PubMed, Scopus, IEEE Xplore, and Web of Science. They systematically catalogued datasets (Figure 12A–C), acoustic feature extraction techniques (MDVP, Praat, openSMILE, Librosa), machine learning models (SVM, RF, XGBoost, k-NN), deep architectures (CNN, LSTM, Transformers), and foundation models (Wav2Vec 2.0, Whisper).

The review provided an exhaustive meta-analysis of methodological rigor, identifying persistent systematic biases that inflate published performance metrics.

#### Critical Research Gaps Identified Across 69 Studies
1. **Severe Internal Validation Bias (~70% of Studies Lack External or Subject-Wise Independence):**
   > *"A critical limitation across the current literature is the pervasive reliance on internal validation strategies that fail to reflect real-world deployment conditions. Of the 69 reviewed studies, approximately 70% employed internal methods, such as k-fold or fixed train–test splits, while less than 15% of studies conducted external or cross-dataset validation. This overreliance on internal evaluation inflates confidence in model performance... Without subject-independent or external validation, reported metrics may reflect overfitting to dataset-specific artifacts..."* (Sedigh Malekroodi et al., Section 4.3, p. 21).
2. **Pervasive Overfitting from Single-Dataset Reliance (>64% of Studies):**
   Figure 12C demonstrates that **almost two-thirds of all published studies rely exclusively on a single small dataset** (typically $N < 100$). When multi-dataset studies evaluated models on cross-dataset transfers, accuracy collapsed from $>90\%$ to near random chance, proving that models memorize recording room reverberation, microphone response, and language rather than disease-specific dysarthria.
3. **Synthetic Artefacts and False-Positive Inflation from SMOTE:**
   The authors found that class imbalance is frequently treated by applying synthetic minority oversampling (SMOTE) indiscriminately across the dataset prior to cross-validation. This synthesizes artificial feature combinations that mask high false-positive rates. In clinical practice, this yields unacceptably low specificity (e.g., Hawi et al. achieved 88.8% accuracy but only 71.1% specificity, producing excessive false alarms).
4. **The Clinician Trust Dilemma in Foundation Models:**
   Surveying recent foundation model deployments (including Dao et al. [36] and their own experiments), the authors conclude:
   > *"Despite their promise, foundation models have key clinical limitations. Their embeddings lack interpretability, making it difficult to identify which vocal biomarkers drive predictions, critical for clinician trust... Moreover, most studies fine-tuned only the top layers... Without careful domain adaptation and robust validation, these models risk overfitting..."* (Sedigh Malekroodi et al., Section 4.2, p. 20).
5. **Absence of Signal Quality Triage and Hardware Standardization:**
   While clinical datasets rely on professional condenser microphones in acoustic booths, remote telemonitoring datasets suffer from background noise, clipping, and microphone distance variations. In 69 reviewed studies, **almost none implemented an automated signal quality gate** to screen, flag, or reject substandard audio prior to feeding it into predictive models.

---

## 3. Cross-Paper Synthesis: The Five Core Research Gaps

Synthesizing across these five 2024–2025 papers reveals **five systemic deficiencies** in current state-of-the-art literature:

```
========================================================================================================
                               THE FIVE FUNDAMENTAL GAPS IN CURRENT RESEARCH
========================================================================================================

 [GAP 1: THE PROGRESSION VOID]
 Binary Classification Saturation vs. Continuous Motor Progression Void
 -> 95%+ of studies (Dao, Rabie, Siniukov, Sedigh Malekroodi) treat PD as a static binary label.
 -> Siniukov et al. & Dao et al. explicitly admit the total omission of severity progression.
 -> Clinicians need to track continuous motor_UPDRS deterioration, not just diagnose known patients.

 [GAP 2: THE FOUNDATION MODEL DILEMMA]
 Massive Compute & Uninterpretable Black Boxes vs. Edge Deployability & Biomechanical Trust
 -> Foundation models (Whisper, Wav2Vec 2.0) have 300M - 1.5B parameters (Dao, Sedigh Malekroodi).
 -> Require high-end server GPUs (A100s); impossible to run on low-power edge microcontrollers.
 -> 1024-d latent vectors lack physiological meaning; clinicians cannot verify acoustic mechanisms.

 [GAP 3: METHODOLOGICAL VALIDATION CRISIS]
 Subject Leakage, In-Sample Pooling, and Artificial SMOTE Inflation
 -> 70% of studies use internal random splits that leak patient voice identities (Sedigh Malekroodi).
 -> Yields artificially inflated >99% accuracies that collapse to 54.4% on telemonitoring (Rabie).
 -> Indiscriminate SMOTE creates synthetic audio artifacts and degrades real-world clinical specificity.

 [GAP 4: LONGITUDINAL MODEL COLLAPSE & FEATURE BLINDNESS]
 Catastrophic Overfitting of Deep Longitudinal Models & Absence of Feature Selection
 -> Complex neural mixed-effects models (GNMM, NME-MLP) fail catastrophically (MSE > 96 vs GAMM 6.56)
    due to unregularized capacity on limited longitudinal patient cohorts (Tong et al., 2025).
 -> No principled variable selection mechanism exists in longitudinal literature; reliance on trial-and-error.

 [GAP 5: ACOUSTIC CHANNEL CONFOUNDING & ABSENCE OF SIGNAL QUALITY GATES]
 Hardware Domain Shift, Telephonic Downsampling, and Zero Audio Quality Screening
 -> Real-world telemonitoring introduces clipping, ambient noise, and microphone variations.
 -> Models blindly generate predictions even on corrupted, silent, or clipped audio files.
 -> The end-to-end edge telemedicine workflow envisioned by Tong et al. (2025) remains completely unbuilt.
========================================================================================================
```

---

## 4. Our Proposed Technical Solution: Planned Implementation Blueprint

To overcome these five fundamental gaps, our major project proposes **NeuroVox**: an end-to-end, edge-deployable, explainable machine learning architecture explicitly engineered for **longitudinal motor progression prediction** and **quality-gated phonatory analysis**.

```
                                  NEUROVOX SYSTEM ARCHITECTURE
                                  
  +-----------------------------------------------------------------------------------------------+
  |                                INPUT: SUSTAINED PHONATION (/a/)                               |
  +-----------------------------------------------------------------------------------------------+
                                                  |
                                                  v
  +-----------------------------------------------------------------------------------------------+
  | STAGE 1: SIGNAL TRIAGE & HARDWARE-AGNOSTIC QUALITY SCREENING (Solves Gap 5)                   |
  | - Intensity Normalization to 70 dB SPL; Boundary Silence Trimming (0.2s)                      |
  | - Quality Gates: Sampling Rate (>=22.05 kHz), Clipping Check, SNR (>15 dB), Duration (3-5s),  |
  |   Voiced Fraction (>=30%). Automated PASS / WARN / REJECT triage.                             |
  +-----------------------------------------------------------------------------------------------+
                                                  | (PASS / WARN)
                                                  v
  +-----------------------------------------------------------------------------------------------+
  | STAGE 2: BIOMECHANICALLY GROUNDED ACOUSTIC FEATURE EXTRACTION (Solves Gap 2)                  |
  | - 16 MDVP-Standard Biomarkers (Parselmouth/Praat): Jitter (x5), Shimmer (x6), HNR, NHR,       |
  |   Fo, Fhi, Flo; plus Dysphonic Measures (PPE, RPDE, DFA, Spread1/2, D2).                      |
  | - Track B Extended: Cepstral Peak Prominence Smoothed (CPPS) + 13 MFCCs + deltas.             |
  +-----------------------------------------------------------------------------------------------+
                         |                                                 |
                         v                                                 v
  +---------------------------------------------+   +---------------------------------------------+
  | TRACK A: LONGITUDINAL PROGRESSION (Gap 1&4) |   | TRACK B: QUALITY-GATED SCREENING (Gap 2&3)  |
  | - Dataset: UCI Telemonitoring (5,875 samples|   | - Cross-Cohort: UCI 195 + Multi-center data |
  |   across 42 subjects over 6 months)         |   | - Subject-Wise 5-Fold GroupKFold Split      |
  | - Target: Continuous motor_UPDRS            |   | - In-Fold SMOTE (zero test-leakage)         |
  | - Causal Feature Engine: Rolling voice      |   | - Edge Model: Calibrated Random Forest /    |
  |   deltas, biomarker slopes, days elapsed    |     LightGBM classifier with threshold tuning   |
  | - Personalized Delta Progression Setup      |   | - Domain Robustness: Quantile harmonisation |
  | - Multi-Horizon Nowcast & 28-Day Forecast   |     & microphone perturbation testing           |
  +---------------------------------------------+   +---------------------------------------------+
                         |                                                 |
                         +------------------------+------------------------+
                                                  |
                                                  v
  +-----------------------------------------------------------------------------------------------+
  | STAGE 3: EXPLAINABLE AI & DISTRIBUTION-FREE UNCERTAINTY QUANTIFICATION (Solves Gap 2 & 4)     |
  | - Exact TreeSHAP Game-Theoretic Attribution: Local patient waterflow plots + global rankings  |
  |   directly tied to vocal fold biomechanics (pitch perturbation, noise, amplitude tremor).     |
  | - Subject-Grouped Conformal Prediction: Inductive / Jackknife+ conformal calibration yielding |
  |   guaranteed 90% empirical coverage prediction intervals [UPDRS_low, UPDRS_high].             |
  +-----------------------------------------------------------------------------------------------+
                                                  |
                                                  v
  +-----------------------------------------------------------------------------------------------+
  | STAGE 4: EDGE HARDWARE IMPLEMENTATION & CLINICAL DASHBOARD (Solves Gap 1, 2, & 5)             |
  | - Embedded Edge Hardware: Raspberry Pi 4 (Quad-core ARM Cortex-A72 @ 1.5 GHz, 4 GB RAM)      |
  | - Audio Input: USB Studio Condenser Microphone (44.1 kHz, 16-bit PCM)                         |
  | - On-Device Latency: Sub-150 ms inference; RAM footprint < 45 MB (vs. 1.5B param foundation)   |
  | - Interactive Clinician Interface: Longitudinal patient history, CUSUM trend deviation alert,  |
  |   population drift monitoring (PSI / KS-test), and PDF clinical progress export.               |
  +-----------------------------------------------------------------------------------------------+
```

---

## 5. Master Gap-to-Solution Mapping Matrix

The following structured matrix explicitly links the findings of each 2024–2025 paper to our planned technical deliverables across the project lifecycle:

| Paper & Citation | Explicit / Implicit Gap Identified in Literature | Literature Evidence & Benchmarks | Our Planned Implementation Deliverable | Review Phase Target |
| :--- | :--- | :--- | :--- | :--- |
| **Dao et al.** (*IEEE JBHI*, July 2025) | **Gap 2:** Prohibitive parameter scale (~1.5B params); models cannot run on edge hardware. | Whisper Large V3 & Wav2Vec 2.0 require datacenter GPUs; latency > 2s; inaccessible to home monitoring. | **Lightweight Edge Phonation Pipeline:** Parselmouth/Praat feature extraction coupled with gradient-boosted trees and GAM; executes on Raspberry Pi 4 in < 150 ms with < 45 MB RAM. | **Review-1 & Final Review** |
| **Dao et al.** (*IEEE JBHI*, July 2025) | **Gap 1:** Relegation of longitudinal progression to future work; static binary screening only. | ICEBERG longitudinal monthly calls explicitly left for future work; only static cross-sectional classification reported. | **Longitudinal Progression Tracking Engine (Track A):** Direct prediction of continuous motor_UPDRS and 28-day forward trajectory on 5,875 telemonitoring sessions. | **Review-1 & Review-2** |
| **Rabie & Akhloufi** (*Discover AI*, March 2025) | **Gap 3:** Methodological leakage; inflated lab accuracies (>99%) collapsing on telemonitoring (54.4%). | DBN+ANFIS on UCI Telemonitoring achieved only 54.4% AUC due to poor generalization across subject sessions. | **Strict Subject-Wise Cross-Validation:** 5-fold `GroupKFold` grouped by patient ID; temporal forward-chaining; zero record-level leakage; realistic, uninflated metrics. | **Review-1** |
| **Rabie & Akhloufi** (*Discover AI*, March 2025) | **Gap 2:** Lack of Explainable AI (XAI) creating clinical ambiguity and lack of physician trust. | Authors state DL decision-making ambiguity prevents clinical translation; XAI is urgently required. | **Dual-Perspective SHAP Engine:** Global TreeSHAP feature rankings and patient-specific waterfall force plots mapping directly to physiological vocal fold pathology. | **Review-2** |
| **Siniukov et al.** (*USC / UCI*, 2025) | **Gap 1:** Explicit omission of symptom severity and motor progression monitoring. | Authors explicitly state: *"the model does not assess symptom severity, which is crucial for tracking disease progression..."* | **Personalised Progression Delta Modeling:** Predicting $\Delta\text{motor\_UPDRS}$ relative to each patient's baseline visit; benchmarking against zero-change and linear trend baselines. | **Review-2** |
| **Siniukov et al.** (*USC / UCI*, 2025) | **Gap 2:** Biomechanically uninterpretable representations derived from HuBERT deep embeddings. | Authors state: *"it remains unclear which specific speech features are identified as markers of PD... limits interpretability."* | **Grounded Acoustic Biomechanic Extraction:** 16 MDVP-standard acoustic parameters (jitter, shimmer, HNR) + CPPS, providing verifiable vocal fold biomechanical semantics. | **Review-1 & Review-2** |
| **Tong et al.** (*UT Dallas / Duke*, 2025) | **Gap 4:** Catastrophic failure and overfitting of neural mixed-effects models (GNMM MSE 96.82 vs GAMM 6.56). | Deep longitudinal networks overfit on limited patient cohorts ($n \gg p$); lack of inductive bias for intra-subject correlations. | **Regularized Time-Aware Progression Ensemble:** GAMM and Ridge/Random Forest baselines augmented with causal rolling voice deltas, past slopes, and elapsed time features. | **Review-1 & Review-2** |
| **Tong et al.** (*UT Dallas / Duke*, 2025) | **Gap 4:** Complete lack of explicit variable-selection mechanisms in longitudinal models. | Authors explicitly note they picked features by manual trial-and-error, causing variance inflation and noisy predictions. | **Principled Game-Theoretic Feature Selection:** TreeSHAP importance ranking and L1-regularization pruning to eliminate uninformative acoustic dimensions systematically. | **Review-1 & Review-2** |
| **Tong et al.** (*UT Dallas / Duke*, 2025) | **Gap 5:** Unbuilt telemedicine workflow; edge feature extraction left as an unimplemented vision. | Section 5 outlines a theoretical edge-to-clinic pipeline with automated trend alerts, but provides zero implementation. | **Physical Telemedicine Implementation:** Fully realized end-to-end prototype on Raspberry Pi 4 + USB mic + local SQLite history + CUSUM clinical trend alerts. | **Review-2 & Final Review** |
| **Sedigh Malekroodi et al.** (*Bioeng.*, Nov 2025) | **Gap 3:** 70% of studies suffer from internal validation bias; SMOTE oversampling masks poor clinical specificity. | Indiscriminate SMOTE yields synthetic artifacts; high reported accuracy masks low specificity (e.g. 71.1% in Hawi et al.). | **Strict In-Fold Preprocessing Protocol:** SMOTE restricted strictly within training folds; reporting balanced sensitivity, specificity, and precision-recall AUROC. | **Review-1** |
| **Sedigh Malekroodi et al.** (*Bioeng.*, Nov 2025) | **Gap 5:** Total absence of automated signal quality screening in telemonitoring literature. | 69 reviewed studies lack pre-inference audio triage, processing corrupted, clipped, or ambient-noise recordings blindly. | **Automated Audio Quality Gate (`quality.py`):** Multi-stage triage checking sampling rate ($\ge 22.05\text{ kHz}$), clipping, SNR ($>15\text{ dB}$), and voiced fraction with hard rejection. | **Review-1 & Review-2** |
| **All 5 Papers** (Dao, Rabie, Siniukov, Tong, Sedigh Malekroodi) | **Gap 4:** Absence of calibrated prediction intervals and statistical uncertainty bounds. | All reviewed models yield point predictions or uncalibrated softmax scores without statistical guarantees. | **Subject-Grouped Conformal Prediction:** Inductive conformal calibration on held-out subject folds, guaranteeing 90% empirical coverage for motor_UPDRS forecast intervals. | **Review-2** |

---

## 6. Phased Implementation Roadmap & Academic Milestones

To align with the departmental review cycle of the Department of Electronics and Communication Engineering, the proposed technical solution is partitioned across four structured phases:

```
+---------------------------------------------------------------------------------------------------+
|                                     PROJECT MILESTONE TIMELINE                                    |
+---------------------------------------------------------------------------------------------------+
| REVIEW-0: Planning & Formative Gap Analysis (Current Stage)                                       |
| - Synthesis of 2024-2025 literature; isolation of 5 core research gaps.                           |
| - Formulation of dual-track system architecture (Progression vs Screening).                       |
| - Mathematical formulation of causal time-aware features and conformal prediction.                |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| REVIEW-1: Signal Preprocessing, Rigorous Validation Setup & Baseline Progression                  |
| - Implementation of MDVP acoustic feature extraction (Parselmouth/Praat) and quality triage gate.  |
| - Construction of leak-free 5-Fold Subject-Wise GroupKFold cross-validation harness.              |
| - Benchmark baseline progression models on UCI Telemonitoring (GAMM, LMM, Random Forest, Ridge).  |
| - Track B baseline screening classifier with in-fold SMOTE and threshold calibration.             |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| REVIEW-2: Time-Aware Feature Engine, Explainability & Conformal Calibration                       |
| - Engineering causal rolling features (historical voice deltas, past slopes, days since baseline).|
| - 28-day longitudinal forecast horizon and personalised progression delta modeling.               |
| - Full integration of TreeSHAP explainability engine (local waterfall + global importance).       |
| - Subject-grouped conformal prediction module establishing guaranteed 90% coverage intervals.     |
| - Audio quality screening module (`quality.py`) and microphone robustness perturbation tests.     |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| FINAL REVIEW: Edge Hardware Integration, Clinician Interface & Full System Validation             |
| - Embedded deployment on Raspberry Pi 4 with USB condenser microphone interface (<150 ms latency).|
| - Interactive clinician dashboard with longitudinal patient history and CUSUM trend deviation.    |
| - Cross-dataset domain shift evaluation (UCI to external clinical cohorts) and drift monitoring.  |
| - Comprehensive project report, model card, user guide, and clinical decision-support disclaimer. |
+---------------------------------------------------------------------------------------------------+
```

---

## 7. Feasibility and Justification of the Project Title

The formal title of this major project is:
> **"Time-Aware Explainable Machine Learning for Predicting Motor Symptom Progression in Early Parkinson's Disease Using Voice Biomarkers"**

Each term in this title is directly justified by the empirical gaps identified in the 2024–2025 literature:
1. **"Time-Aware":** Overcomes **Gap 1 & Gap 4** (the static classification fixation identified by Dao et al., Siniukov et al., and Rabie & Akhloufi; and the non-causal evaluation protocols identified in Tong et al.). Models symptoms as dynamic longitudinal trajectories using causal rolling features and 28-day forecast horizons.
2. **"Explainable Machine Learning":** Directly resolves **Gap 2** (the clinical ambiguity and regulatory roadblock highlighted by Rabie & Akhloufi, Sedigh Malekroodi et al., and Siniukov et al.). Replaces opaque deep representations with game-theoretic Shapley values (SHAP) mapped directly to biomechanical vocal parameters.
3. **"Predicting Motor Symptom Progression in Early Parkinson's Disease":** Directly targets the clinical telemonitoring objective neglected by 95% of published works. Provides quantitative motor_UPDRS estimation rather than redundant binary screening for already diagnosed patients.
4. **"Voice Biomarkers":** Leverages non-invasive, low-cost phonation signals capable of remote home acquisition via commodity microphones, fulfilling the scalable telemedicine vision outlined by Tong et al. while keeping computational demands small enough for edge microcontrollers.

---

## 8. References (The Core Review-0 Corpus)

1. **Dao, Q., Jeancolas, L., Mangone, G., Sambin, S., Chalançon, A., Gomes, M., Lehéricy, S., Corvol, J.-C., Vidailhet, M., Arnulf, I., Petrovska Delacrétaz, D., & El-Yacoubi, M. A.** (2025). Detection of Early Parkinson’s Disease by Leveraging Speech Foundation Models. *IEEE Journal of Biomedical and Health Informatics*, 29(7), 5181–5192. DOI: [10.1109/JBHI.2025.3548971](https://doi.org/10.1109/JBHI.2025.3548971).
2. **Rabie, H., & Akhloufi, M. A.** (2025). A review of machine learning and deep learning for Parkinson’s disease detection. *Discover Artificial Intelligence*, 5(24), 1–17. DOI: [10.1007/s44163-025-00241-9](https://doi.org/10.1007/s44163-025-00241-9).
3. **Siniukov, M., Xing, E., Attaripour Isfahani, S., & Soleymani, M.** (2025). Towards a Generalizable Speech Marker for Parkinson’s Disease Diagnosis. *arXiv preprint / University of Southern California & UC Irvine*, 1–15.
4. **Tong, R., Wang, L., Wang, T., & Yan, W.** (2025). Predicting Parkinson’s Disease Progression Using Statistical and Neural Mixed Effects Models: A Comparative Study on Longitudinal Biomarkers. *Comparative Longitudinal Study, University of Texas at Dallas, Duke University & Zhejiang University*, 1–20.
5. **Sedigh Malekroodi, H., Lee, B.-i., & Yi, M.** (2025). Voice-Based Detection of Parkinson’s Disease Using Machine and Deep Learning Approaches: A Systematic Review. *Bioengineering*, 12(11), 1279, 1–29. DOI: [10.3390/bioengineering12111279](https://doi.org/10.3390/bioengineering12111279).
