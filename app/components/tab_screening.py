"""Subject profiles and single-recording voice screening."""
from pathlib import Path
import json
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.audio_source import BrowserMicSource, FileSource, WavBytesSource
from src.data.subject_store import SEX_OPTIONS, SubjectStore
from src.features.audio import FEATURE_NAMES

TREND_FEATURES = {
    "Jitter (percentage points)": ("MDVP:Jitter(%)", 100),
    "Shimmer (percentage points)": ("MDVP:Shimmer", 100),
    "HNR (dB)": ("HNR", 1),
    "PPE estimate (bits)": ("PPE", 1),
}


def _add_subject(store):
    with st.expander("Add subject"):
        with st.form("add_subject", clear_on_submit=True):
            code = st.text_input("Pseudonym code", help="Use a study code such as NV-001. Omit real names.")
            age = st.number_input("Age in years (optional)", 0, 120, value=None, step=1)
            sex = st.selectbox("Sex", SEX_OPTIONS)
            notes = st.text_area("Research notes (optional)", help="Omit names and identifying details.")
            consent = st.checkbox("The subject consents to local storage of their profile, voice and screening results.")
            if st.form_submit_button("Save subject"):
                try:
                    subject_id = store.add_subject(code, age, sex, notes, consent)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.session_state["selected_subject"] = subject_id
                    st.success("Subject added.")


def _new_recording(store, subject, model, threshold, version):
    subject_id = subject["subject_id"]
    st.subheader("New recording")
    st.caption("Screen one sustained ‘aaah’. The quality gate runs before the 16-feature screening model.")
    mode = st.radio("Audio input", ["Upload WAV", "Browser microphone", "Sample WAV"],
                    horizontal=True, key=f"source_{subject_id}")
    with st.form(f"capture_{subject_id}_{mode}", clear_on_submit=True):
        if mode == "Upload WAV":
            audio = st.file_uploader("Choose a WAV", type=["wav"], key=f"wav_{subject_id}")
        elif mode == "Browser microphone":
            audio = st.audio_input("Record a sustained vowel", key=f"mic_{subject_id}")
        else:
            st.caption("The synthetic example will be saved to the selected profile.")
        submitted = st.form_submit_button(f"Screen and save for {subject['pseudonym_code']}")
    if not submitted:
        return
    if mode != "Sample WAV" and audio is None:
        st.warning("Provide a recording first.")
        return
    try:
        if mode == "Sample WAV":
            source = FileSource(Path(__file__).resolve().parents[2] / "data/sample_audio.wav")
        elif mode == "Browser microphone":
            source = BrowserMicSource(audio.getvalue())
        else:
            source = WavBytesSource(audio.getvalue())
        result = store.screen_and_save(subject_id, source, model, threshold, version)
    except (RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
        st.error(f"Could not save this recording. {exc}")
        return
    quality = result["quality"]
    if result["status"] == "REJECTED":
        st.error("Quality REJECT. " + " ".join(quality.rejection_reasons))
        return
    st.success(f"Screening indicator: {result['screening_label']} · "
               f"Probability {result['pd_probability']:.1%} · Quality {quality.status.value}")
    for warning in quality.warnings:
        st.warning(warning)
    with st.expander("Acoustic measurements"):
        st.table(result["readable_features"])


def _explain_recording(model, features):
    """Show the local contributions for one forest underlying the calibrated model."""
    pipeline = model.calibrated_classifiers_[0].estimator
    scaled = pipeline.named_steps["scaler"].transform([[features[name] for name in FEATURE_NAMES]])
    values = shap.TreeExplainer(pipeline.named_steps["rf"]).shap_values(scaled)
    contributions = values[1][0] if isinstance(values, list) else np.asarray(values)[0, :, 1]
    ranked = pd.Series(contributions, index=FEATURE_NAMES).sort_values(key=abs).tail(10)
    fig, ax = plt.subplots()
    ranked.plot.barh(ax=ax)
    ax.set_xlabel("Contribution to the underlying forest score")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _profile(store, subject, model, version):
    subject_id = subject["subject_id"]
    rows = store.recordings(subject_id)
    st.subheader("Subject profile")
    st.text(f"{subject['pseudonym_code']} · Age {subject['age'] if subject['age'] is not None else 'unspecified'}"
            f" · Sex {subject['sex']} · Consent given · Created {subject['created_at']}")
    if subject["notes"]:
        st.text(subject["notes"])
    if rows:
        table = pd.DataFrame(rows).rename(columns={
            "recorded_at": "Recorded (UTC)", "quality_flag": "Quality",
            "screening_label": "Screening indicator", "screening_probability": "Probability",
        })
        st.dataframe(table[["Recorded (UTC)", "Quality", "Screening indicator", "Probability"]],
                     hide_index=True)
        features = [json.loads(row["features_json"]) for row in rows]
        st.markdown("**Change from this subject's baseline**")
        st.caption("Each value is the difference from the first accepted recording. PPE is a profile-only estimate.")
        feature = st.selectbox("Trend feature", TREND_FEATURES.keys(), key=f"trend_{subject_id}")
        name, scale = TREND_FEATURES[feature]
        values = pd.Series([row.get(name) for row in features], dtype="float64")
        if pd.isna(values.iloc[0]):
            st.info("This feature was unavailable in the baseline recording.")
        else:
            trend = pd.DataFrame({"Recorded (UTC)": pd.to_datetime(table["Recorded (UTC)"], format="ISO8601"),
                                  feature: (values - values.iloc[0]) * scale})
            st.line_chart(trend, x="Recorded (UTC)", y=feature)
            st.dataframe(trend, hide_index=True)
        if model is not None and rows[-1]["model_version"] == version and st.checkbox(
            "Explain latest recording with SHAP", key=f"explain_{subject_id}"
        ):
            _explain_recording(model, features[-1])
    else:
        st.info("The first accepted recording establishes this subject's baseline.")

    st.download_button("Export subject CSV", store.export_csv(subject_id),
                       file_name=f"{subject['pseudonym_code']}.csv", mime="text/csv", key=f"csv_{subject_id}")
    with st.expander("Delete subject"):
        confirmed = st.checkbox(f"Delete {subject['pseudonym_code']}, their recordings and WAV files.",
                                key=f"confirm_delete_{subject_id}")
        if st.button("Permanently delete subject", disabled=not confirmed, key=f"delete_{subject_id}"):
            store.delete_subject(subject_id)
            st.rerun()


def render_screening_tab(model, metrics, store: SubjectStore, model_version: str):
    _add_subject(store)
    subjects = {s["subject_id"]: s for s in store.list_subjects()}
    if not subjects:
        st.info("Add a subject with consent to start recording.")
        return
    selected = st.selectbox("Subject", list(subjects), key="selected_subject",
                            format_func=lambda key: subjects[key]["pseudonym_code"])
    subject = subjects[selected]
    threshold = metrics.get("track_b_screening", {}).get("mean_nested_threshold")
    if model is None or threshold is None:
        st.warning("New recording requires the screening model and its decision threshold.")
    else:
        _new_recording(store, subject, model, threshold, model_version)
    _profile(store, subject, model, model_version)
    st.caption("Raspberry Pi and USB microphone integration: PENDING HARDWARE.")
