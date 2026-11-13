"""Tab 2: Longitudinal Motor Progression Explorer Component."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


def render_progression_tab(progression_model, feature_names: list, tele_features_path: Path):
    """Render Tab 2: Progression Explorer."""
    st.markdown("### 📈 Longitudinal Motor Symptom Progression Explorer (Track A)")
    st.write(
        "Explore how motor symptom severity (`motor_UPDRS`) evolves over time for individual patients. "
        "The model ingests longitudinal vocal biomarkers using strictly causal historical features, "
        "producing point predictions and calibrated 90% uncertainty intervals."
    )

    if not tele_features_path.is_file():
        st.warning(f"Processed telemonitoring feature cache not found at {tele_features_path}.")
        return

    df_all = pd.read_parquet(tele_features_path)

    # Choice of patient input
    source_choice = st.radio(
        "Patient Data Source:",
        ["Select Preloaded Cohort Patient (N=42)", "Upload Custom Longitudinal CSV"],
        horizontal=True
    )

    active_patient_df = None
    subject_label = "1"

    if source_choice == "Select Preloaded Cohort Patient (N=42)":
        avail_subjects = sorted(df_all["subject#"].unique())
        col_sel, col_info = st.columns([1, 2])
        with col_sel:
            selected_subj = st.selectbox("Select Patient ID:", avail_subjects, index=0)
            subject_label = str(selected_subj)

        active_patient_df = df_all[df_all["subject#"] == selected_subj].sort_values("test_time").copy()

        with col_info:
            age = int(active_patient_df["age"].iloc[0]) if "age" in active_patient_df.columns else "N/A"
            sex = "Male" if active_patient_df["sex"].iloc[0] == 0 else "Female" if "sex" in active_patient_df.columns else "N/A"
            t_span = active_patient_df["test_time"].max() - active_patient_df["test_time"].min()
            n_obs = len(active_patient_df)
            st.markdown(f"""
            **Patient Profile:**  
            Age: **{age}** | Sex: **{sex}** | Study Span: **{t_span:.1f} days** | Total Phonations: **{n_obs}**
            """)

    else:
        uploaded_csv = st.file_uploader("Upload longitudinal feature CSV", type=["csv"])
        if uploaded_csv is not None:
            active_patient_df = pd.read_csv(uploaded_csv).sort_values("test_time").copy()
            subject_label = "Uploaded Patient"

    if active_patient_df is not None and len(active_patient_df) > 0:
        # Check required features
        missing_feats = [f for f in feature_names if f not in active_patient_df.columns]
        if missing_feats:
            st.error(f"Uploaded data is missing {len(missing_feats)} engineered features: {missing_feats[:5]}...")
            return

        # Run predictions
        X_patient = active_patient_df[feature_names].values
        point_preds, lower_bounds, upper_bounds = progression_model.predict_intervals(X_patient)

        times = active_patient_df["test_time"].values
        actual_updrs = active_patient_df["motor_UPDRS"].values if "motor_UPDRS" in active_patient_df.columns else None

        # Trajectory Visualization
        st.markdown(f"#### Longitudinal motor_UPDRS Trajectory for Patient #{subject_label}")

        fig, ax = plt.subplots(figsize=(10, 5))
        # Uncertainty Interval
        ax.fill_between(
            times, lower_bounds, upper_bounds,
            color="#1C6E63", alpha=0.20, label="90% Prediction Interval [q0.05, q0.95]"
        )
        # Point predictions
        ax.plot(times, point_preds, color="#0F3D3E", linewidth=2.4, label="Predicted motor_UPDRS (Nowcast)")

        # Ground truth if available
        if actual_updrs is not None:
            ax.plot(times, actual_updrs, color="#D9534F", linestyle="--", marker="o", markersize=3.5, label="Observed Clinical UPDRS")

        ax.set_title(f"Patient #{subject_label} Motor Progression Over Time", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Test Time (Days from Study Baseline)", fontsize=10)
        ax.set_ylabel("motor_UPDRS Severity Score", fontsize=10)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # 28-day forecast summary
        st.markdown("---")
        st.markdown("#### 28-Day Prognostic Horizon Forecast")
        last_t = times[-1]
        last_pred = point_preds[-1]
        last_low = lower_bounds[-1]
        last_high = upper_bounds[-1]

        c_f1, c_f2, c_f3 = st.columns(3)
        with c_f1:
            st.metric("Latest Visit Day", f"Day {last_t:.1f}")
        with c_f2:
            st.metric("Current motor_UPDRS (Est.)", f"{last_pred:.1f} pts")
        with c_f3:
            st.metric("90% Confidence Interval", f"[{last_low:.1f}, {last_high:.1f}] pts")

        st.caption(
            "Note: Daily UPDRS scores in this telemonitoring cohort were generated via linear interpolation "
            "between 3-month clinic visits. Fluctuations in voice predictions represent day-to-day vocal variability."
        )
