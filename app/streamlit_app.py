"""NeuroVox Main Streamlit Web Application.

A time-aware explainable machine learning platform for Parkinson's Disease voice biomarkers.
Multi-tab layout:
1. Screening Classifier (Voice upload / microphone recording)
2. Progression Explorer (Longitudinal UPDRS trajectory & forecast)
3. Model Insights (Benchmark table, validation schemes, SHAP)
4. About & Limitations (Demographics, domain shift, disclaimers)
"""
import hashlib
import io
import json
from pathlib import Path
import sys

import joblib
import streamlit as st

# Setup paths to import project modules
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.components.styling import apply_custom_css, render_hero_banner, render_stat_cards
from app.components.tab_about import render_about_tab
from app.components.tab_insights import render_insights_tab
from app.components.tab_progression import render_progression_tab
from app.components.tab_screening import render_screening_tab
from app.components.tab_signal_view import render_signal_view_tab
from src.utils.config import load_config
from src.data.subject_store import SubjectStore

# Page configuration
st.set_page_config(
    page_title="NeuroVox — Parkinson's Voice Progression & Screening",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply custom CSS typography and teal theme
apply_custom_css()


@st.cache_resource
def _load_progression(path):
    return joblib.load(path)


@st.cache_resource
def _load_screening(path, modified_ns):
    # Hash exactly the bytes passed to joblib so saved results identify their model.
    payload = path.read_bytes()
    return joblib.load(io.BytesIO(payload)), "sha256:" + hashlib.sha256(payload).hexdigest()


def screening_artifact(artifacts_dir):
    path = artifacts_dir / "screening_model.joblib"
    return _load_screening(path, path.stat().st_mtime_ns) if path.is_file() else (None, "")


def load_models(artifacts_dir: Path):
    prog_path = artifacts_dir / "progression_model.joblib"
    progression = _load_progression(prog_path) if prog_path.is_file() else None
    return progression, screening_artifact(artifacts_dir)[0]


@st.cache_data
def load_metadata_and_features(artifacts_dir: Path):
    """Load metrics JSON and feature list with caching."""
    metrics_path = artifacts_dir / "metrics.json"
    features_path = artifacts_dir / "progression_features.json"

    metrics_data = {}
    if metrics_path.is_file():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)

    feature_names = []
    if features_path.is_file():
        with open(features_path, "r", encoding="utf-8") as f:
            feature_names = json.load(f).get("features", [])

    return metrics_data, feature_names


def main():
    config = load_config()
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])
    tele_features_path = Path(config["paths"]["processed_data_dir"]) / "telemonitoring_features.parquet"

    prog_path = artifacts_dir / "progression_model.joblib"
    prog_model = _load_progression(prog_path) if prog_path.is_file() else None
    scr_model, model_version = screening_artifact(artifacts_dir)
    metrics_data, feature_names = load_metadata_and_features(artifacts_dir)

    # 1. Header & Dynamic Stat Cards
    render_hero_banner()
    screening = metrics_data.get("track_b_screening", {})
    auroc = screening.get("metrics_at_nested_threshold", {}).get("auroc")
    n_subjects = screening.get("n_subjects")
    notice = "Research prototype, not a medical device or diagnosis."
    if auroc is not None and n_subjects:
        notice += (f" Screening accuracy is close to chance on current training data "
                   f"(AUROC ~{auroc:.2f}, {n_subjects} subjects).")
    else:
        notice += " Screening validation metrics are unavailable."
    st.warning(notice)
    render_stat_cards(metrics_data)

    # 2. Sidebar
    with st.sidebar:
        st.markdown("### 🧠 NeuroVox System")
        st.markdown(
            "An academic machine learning research platform for modeling Parkinson's Disease "
            "vocal biomarkers longitudinally and in screening settings."
        )
        st.markdown("---")
        st.markdown("**Core Capabilities:**")
        st.markdown(
            "1. **Track A (Progression):** Time-aware causal features predicting motor UPDRS severity.\n"
            "2. **Track B (Screening):** Calibrated Random Forest on Parselmouth acoustic features.\n"
            "3. **Explainability:** SHAP TreeExplainer & temporal dynamics."
        )
        st.markdown("---")
        st.markdown("**Integrity & Disclaimers:**")
        st.caption("• Subject-grouped cross-validation (zero subject leakage)\n• No hardcoded credentials\n• Not a certified medical device")

    # 3. Main Multi-Tab Interface
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Subjects & voice screening",
        "📈 Progression Explorer",
        "🔬 Signal View",
        "📊 Model Insights",
        "ℹ️ About & Limitations"
    ])

    with tab1:
        render_screening_tab(scr_model, metrics_data, SubjectStore(), model_version)

    with tab2:
        if prog_model is not None:
            render_progression_tab(prog_model, feature_names, tele_features_path)
        else:
            st.error("Progression model artifact missing. Please run `python scripts/train_progression.py`.")

    with tab3:
        render_signal_view_tab()

    with tab4:
        render_insights_tab(metrics_data, figures_dir)

    with tab5:
        render_about_tab(metrics_data)


if __name__ == "__main__":
    main()
