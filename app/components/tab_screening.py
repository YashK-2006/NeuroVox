"""Tab 1: Voice Screening Classifier Component."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import shap
import streamlit as st

from src.audio_source import BrowserMicSource
from src.features.audio import FEATURE_NAMES
from src.features.quality import QualityStatus
from src.pipeline import run_screening_pipeline
from src.utils.config import load_config


def render_screening_tab(screening_model, metrics_data: dict, artifacts_dir: Path):
    """Render Tab 1: Vocal Screening (PD vs Healthy)."""
    st.markdown("### 🎙️ Voice Biomarker Screening (Sustained Vowel `/a/`)")
    st.write(
        "Upload or record a 3–5 second sustained phonation of the vowel sound **'aaah'**. "
        "The model trims recording transients, normalizes acoustic loudness to 70 dB SPL, "
        "and extracts 16 clinical vocal perturbation features via Parselmouth/Praat."
    )

    opt_thresh = metrics_data.get("track_b_screening", {}).get("optimal_threshold", 0.64)

    # Audio input choices
    col_input1, col_input2 = st.columns([1, 1])
    with col_input1:
        st.markdown("**Option A: Microphone Recording**")
        recorded_audio = st.audio_input("Record yourself saying 'aaaah' for 3–5 seconds")
    with col_input2:
        st.markdown("**Option B: File Upload**")
        uploaded_file = st.file_uploader("Upload a .wav file", type=["wav"])

    # Quick demo audio loader
    sample_wav = Path("data/sample_audio.wav")
    use_sample = False
    if sample_wav.is_file():
        if st.button("🎵 Load Demo Sustained Vowel Sample (220 Hz Synthetic)", type="secondary"):
            use_sample = True

    active_audio_bytes = None
    if recorded_audio is not None:
        active_audio_bytes = recorded_audio.getvalue()
    elif uploaded_file is not None:
        active_audio_bytes = uploaded_file.getvalue()
    elif use_sample and sample_wav.is_file():
        with open(sample_wav, "rb") as f:
            active_audio_bytes = f.read()
        st.info("Loaded demo synthetic sample recording.")

    if active_audio_bytes:
        st.audio(active_audio_bytes, format="audio/wav")

        if st.button("🔍 Extract Biomarkers & Screen Voice", type="primary"):
            try:
                audio_source = BrowserMicSource(active_audio_bytes)
                pipeline_result = run_screening_pipeline(
                    audio_source,
                    screening_model,
                    opt_thresh,
                    config=load_config(),
                )
                quality = pipeline_result["quality"]
                st.markdown("---")
                st.markdown("#### Audio Quality Validation Report")

                q_c1, q_c2, q_c3, q_c4 = st.columns(4)
                with q_c1:
                    if quality.status == QualityStatus.PASS:
                        st.success(f"Status: **{quality.status.value}**")
                    elif quality.status == QualityStatus.WARN:
                        st.warning(f"Status: **{quality.status.value}**")
                    else:
                        st.error(f"Status: **{quality.status.value}**")
                with q_c2:
                    st.metric("Estimated SNR", f"{quality.estimated_snr_db:.1f} dB")
                with q_c3:
                    st.metric("Voiced Fraction", f"{quality.voiced_fraction*100:.1f}%")
                with q_c4:
                    st.metric("Duration", f"{quality.duration_sec:.2f} s")

                if quality.warnings:
                    for w in quality.warnings:
                        st.warning(f"⚠️ {w}")

                if pipeline_result["status"] == "REJECTED":
                    for r in quality.rejection_reasons:
                        st.error(f"❌ {r}")
                    st.error(
                        "🛑 **Prediction Aborted:** The audio recording failed pre-inference quality checks. "
                        "The model will never silently predict on corrupted, unvoiced, clipped, or noisy audio. "
                        "Please re-record a sustained 'aaah' for 3–5 seconds in a quiet room."
                    )
                    return

                with st.spinner("Extracting Praat acoustic biomarkers and running calibrated screening pipeline..."):
                    features = pipeline_result["features"]
                    readable = pipeline_result["readable_features"]
                    pd_prob = pipeline_result["pd_probability"]
                    prediction = pipeline_result["prediction"]

                st.markdown("---")
                st.markdown("#### Clinical Voice Analysis Results")

                col_res, col_bio = st.columns([1.2, 1])

                with col_res:
                    if prediction == 1:
                        st.markdown(f"""
                        <div class="result-pd">
                            <b>⚠️ Parkinson's-Consistent Vocal Pattern Detected</b><br>
                            Calibrated PD Likelihood: <b>{pd_prob * 100:.1f}%</b><br>
                            Decision Threshold: <b>{opt_thresh * 100:.1f}%</b>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="result-healthy">
                            <b>✅ Healthy Vocal Pattern Detected</b><br>
                            Calibrated Healthy Likelihood: <b>{(1 - pd_prob) * 100:.1f}%</b><br>
                            PD Likelihood: <b>{pd_prob * 100:.1f}%</b> (Below {opt_thresh * 100:.1f}% threshold)
                        </div>
                        """, unsafe_allow_html=True)

                    st.write("")
                    st.progress(float(pd_prob))
                    st.caption(f"Calibrated Probability Score: {pd_prob * 100:.1f} / 100")

                    # Confidence note based on calibrated probability
                    margin = abs(pd_prob - opt_thresh)
                    if margin > 0.20:
                        conf_level = "High"
                    elif margin > 0.08:
                        conf_level = "Moderate"
                    else:
                        conf_level = "Borderline (Near Decision Boundary)"
                    st.info(f"**Confidence Assessment:** {conf_level} (Margin: {margin * 100:.1f} points)")

                with col_bio:
                    st.markdown("**Extracted Acoustic Biomarkers**")
                    for k, v in readable.items():
                        st.markdown(f"<span style='color:#64748B;font-size:0.82rem'>{k}</span><br><b>{v}</b>", unsafe_allow_html=True)

                # Local SHAP explanation for this recording
                st.markdown("---")
                st.markdown("#### Local Feature Attribution (SHAP)")
                st.caption("Shows how each vocal acoustic biomarker pushed the prediction score higher (red) or lower (blue).")

                # Extract base random forest estimator from calibrated pipeline
                try:
                    rf_est = screening_model.calibrated_classifiers_[0].estimator.named_steps["rf"]
                    scaler = screening_model.calibrated_classifiers_[0].estimator.named_steps["scaler"]
                    feat_scaled = scaler.transform([features])
                    explainer = shap.TreeExplainer(rf_est)
                    shap_vals = explainer.shap_values(feat_scaled)
                    
                    # For binary classifier, class 1 shap values
                    if isinstance(shap_vals, list):
                        s_vals = shap_vals[1][0]
                    elif len(shap_vals.shape) == 3:
                        s_vals = shap_vals[0, :, 1]
                    else:
                        s_vals = shap_vals[0]

                    shap_series = pd.Series(s_vals, index=FEATURE_NAMES).sort_values(key=abs, ascending=False).head(10)

                    fig, ax = plt.subplots(figsize=(9, 4.5))
                    colors = ["#E74C3C" if v > 0 else "#1C6E63" for v in shap_series.values[::-1]]
                    ax.barh(shap_series.index[::-1], shap_series.values[::-1], color=colors)
                    ax.axvline(0, color="#333333", linestyle="--", linewidth=0.8)
                    ax.set_title("Local SHAP Contributions to Parkinson's Probability", fontsize=11, fontweight="bold")
                    ax.set_xlabel("SHAP Value (Positive = Pushes toward PD classification)", fontsize=10)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                except Exception as e:
                    st.caption(f"SHAP local plot generation note: {e}")

                st.markdown("""
                <div class="disclaimer-box">
                    🎓 <b>Academic Research Disclaimer:</b> This result is produced by an academic machine learning prototype 
                    trained on small public datasets under controlled recording conditions. It is NOT a medical diagnosis. 
                    Please consult a neurologist for any clinical questions.
                </div>
                """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Could not process audio recording: {e}")
