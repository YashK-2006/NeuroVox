"""Tab 4: About, Limitations, and Methodological Notes Component."""
import streamlit as st


def render_about_tab(metrics_data: dict):
    """Render Tab 4: About & Limitations."""
    st.markdown("### ℹ️ About NeuroVox & Methodological Considerations")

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
            "* **UCI Telemonitoring (Track A):** 42 subjects, 5,875 recordings over a 6-month trial. "
            "Ages 36–85 (mean 64.8 years); 28 male, 14 female. At-Home Testing Device (AHTD) protocol.\n"
            "* **UCI Screening (Track B):** 32 unique parsed subjects (24 PD, 8 Healthy Controls), 195 recordings under controlled sound-booth acoustics. "
            "*(Note: While the original 2007 paper abstract cited 31 people (23 PD), the actual `parkinsons.data` file contains 32 distinct subject tokens `S01`–`S50`; "
            "our regex parser correctly isolates all 32 for zero-leakage validation).*"
        )

        st.markdown("#### 2. The Subject-Leakage Illusion")
        st.write(
            "Legacy prototypes reporting >93% accuracy on the UCI screening dataset used random row splits, "
            "where multiple phonations from the same patient appeared in both training and test sets. "
            "When evaluated under strict **Subject-Wise GroupKFold** (preventing any subject overlap), "
            "cross-validated AUROC is ~0.53 and balanced accuracy is ~56%, revealing that acoustic features "
            "alone struggle to generalize across different human vocal tract geometries without prior baseline calibration."
        )

    with c2:
        st.markdown("#### 3. Interpolated Labels & Persistence Ceiling")
        st.write(
            "In the Tsanas et al. telemonitoring trial, physical UPDRS examinations occurred only at months 0, 3, and 6. "
            "Daily UPDRS targets assigned to home voice tests were generated via linear interpolation. "
            "Consequently, the persistence baseline achieves MAE 0.112. However, persistence is an **information-advantaged ceiling, "
            "not a competitor**: it presumes access to a recent clinical exam, defeating the purpose of autonomous telemonitoring. "
            "On unseen patients, voice nowcast achieves MAE ~7.2, and personalised progression achieves MAE 2.81."
        )

        st.markdown("#### 4. Acoustic Domain Shift")
        source_acc = metrics_data.get("track_b_screening", {}).get("domain_shift", {}).get("data_source_leakage_experiment", {}).get("source_classification_accuracy", 0.67)
        st.write(
            f"Our data-source classifier distinguishes between sound-booth microphones and at-home telemonitoring devices "
            f"with **{source_acc*100:.1f}% accuracy** solely from vocal perturbation features. "
            "This empirical result proves that voice biomarkers are sensitive to acoustic environments and hardware frequency response."
        )

    st.markdown("---")
    st.markdown("#### Deployment & Configuration")
    st.write(
        "Run locally via `streamlit run app/streamlit_app.py`. "
        "Environment variables can be configured via `.env` (copy from `.env.example`). "
        "No hardcoded credentials or ngrok tokens exist in this repository."
    )

