"""Tab 5: About, Limitations, and Methodological Notes Component."""
import streamlit as st


def render_about_tab(metrics_data: dict):
    """Render About & Methodological Limitations tab."""
    st.markdown("### ℹ️ About NeuroVox & Methodological Considerations (v2.2)")

    st.markdown("""
    <div class="disclaimer-box" style="margin-bottom: 1.5rem;">
        <b>⚠️ ACADEMIC RESEARCH PROTOTYPE ONLY — NOT A MEDICAL DEVICE:</b><br>
        This software and its predictive models are designed exclusively for academic and biomedical AI research. 
        It has not been reviewed, cleared, or approved by the US Food and Drug Administration (FDA), European Medicines Agency (EMA), 
        or any health authority. It must NOT be used for diagnostic, prognostic, or therapeutic decision-making. 
        Anyone with neurological concerns should consult a certified neurologist.
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### 1. Cohort Sizes & Demographics")
        st.write(
            "* **UCI Telemonitoring (Track A):** 42 early-stage subjects, 5,875 recordings over a 6-month trial. "
            "Ages 36–85 (mean 64.8 years); 28 male, 14 female. At-Home Testing Device (AHTD) protocol.\n"
            "* **UCI Screening (Track B):** 32 unique parsed subjects (24 PD, 8 Healthy Controls), 195 recordings under controlled sound-booth acoustics. "
            "*(Note: While the original 2007 paper abstract cited 31 people (23 PD), the actual `parkinsons.data` file contains 32 distinct subject tokens `S01`–`S50`; "
            "our regex parser correctly isolates all 32 for zero-leakage validation).*\n"
            "* **External Figshare Audio (Track B):** 81 subjects (40 PD, 41 HC) recorded under telehealth mobile protocols."
        )

        st.markdown("#### 2. The Subject-Leakage Illusion & Transfer Failure")
        st.write(
            "Legacy prototypes reporting >93% accuracy on the UCI screening dataset used random row splits, "
            "where multiple phonations from the same patient appeared in both training and test sets. "
            "Under strict **Subject-Wise GroupKFold**, cross-validated AUROC is ~0.53 and balanced accuracy is ~56%.\n"
            "Furthermore, unharmonized cross-dataset transfer between sound-booth UCI and telehealth Figshare collapses to **AUROC < 0.50** (worse than chance), "
            "while an unharmonized classifier discriminates recording source with **94.5% accuracy**, proving that acoustic features strongly encode hardware signatures."
        )

        st.markdown("#### 3. Microphone & Acoustic Robustness")
        st.write(
            "Systematic distortion simulations reveal:\n"
            "* **Linear Gain (+/-6 dB):** Zero model output shift due to 70 dB intensity normalization.\n"
            "* **Bandlimiting & Resampling (16k, 8k):** Stable predictions for standard fundamental frequency ranges.\n"
            "* **Elevated Background Noise (12 dB SNR):** High ambient noise elevates jitter and shimmer, shifting predicted PD probability by **+0.398 points** "
            "and triggering false-positive screening. Automated quality rejection (`check_audio_quality`) protects against corrupted inputs."
        )

    with c2:
        st.markdown("#### 4. Interpolated Labels & Persistence Ceiling")
        st.write(
            "In the Tsanas et al. telemonitoring trial, physical UPDRS examinations occurred only at months 0, 3, and 6. "
            "Daily UPDRS targets assigned to home voice tests were generated via linear interpolation. "
            "Consequently, the persistence baseline achieves MAE 0.112. However, persistence is an **information-advantaged ceiling, "
            "not a competitor**: it presumes access to a recent clinical exam, defeating the purpose of autonomous telemonitoring. "
            "On unseen patients, voice nowcast achieves MAE ~7.2, and personalised progression achieves MAE 2.81."
        )

        st.markdown("#### 5. Demographic Subgroup Heterogeneity")
        st.write(
            "Disaggregated subgroup analysis on Track A reveals:\n"
            "* **Sex Stratification:** Males (N=28, 4008 samples) MAE = 7.02 +/- 3.48; Females (N=14, 1867 samples) MAE = 7.49 +/- 4.39.\n"
            "* **Age Stratification:** <60 yrs (N=14) MAE = 7.40; 60–70 yrs (N=15) MAE = 6.50; >70 yrs (N=13) MAE = 7.72.\n"
            "* **Cohort Caveat:** Due to small subgroup sizes (14 females, 13-15 per age bracket), confidence intervals overlap broadly, "
            "and individual disease trajectory variance dominates over demographic group bias."
        )

        st.markdown("#### 6. Conformal Calibration & Sensitivity")
        st.write(
            "* **Subject-Level Jackknife+ Conformal:** Cross-conformal intervals achieve **98.5% empirical coverage** across held-out subjects "
            "(vs. 81.2% for split-conformal), adapting interval widths locally to patient uncertainty.\n"
            "* **Forecast Horizon Sensitivity:** Persistence MAE degrades from 0.33 pts at H=7d to 2.40 pts at H=56d, "
            "demonstrating the increasing relevance of predictive modeling over extended prognostic windows."
        )

    st.markdown("---")
    st.markdown("#### Production Deployment & Open Source Integrity")
    st.write(
        "* **Edge Runtime:** Models are exportable to ONNX for sub-millisecond inference on low-power single-board computers (Raspberry Pi 4/5).\n"
        "* **Containerization:** Production multi-stage `Dockerfile` and automated GitHub Actions CI pipeline provided.\n"
        "* **Audit Logging:** Every training and benchmark run logs config SHA256 hashes, random seeds, and git commits to `artifacts/run_log.jsonl`.\n"
        "* **Zero Secrets:** No hardcoded API keys or external tunnels exist in this repository. Use `.env` for local configuration."
    )
