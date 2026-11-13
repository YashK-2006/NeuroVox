"""Unit and integration tests for Streamlit app components and end-to-end functionality."""
from pathlib import Path
import pandas as pd
import pytest

from app.streamlit_app import load_metadata_and_features, load_models
from src.features.audio import extract_parselmouth_features
from src.utils.config import load_config


@pytest.fixture(scope="module")
def app_resources():
    config = load_config()
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    prog_model, scr_model = load_models(artifacts_dir)
    metrics_data, feature_names = load_metadata_and_features(artifacts_dir)
    return {
        "prog_model": prog_model,
        "scr_model": scr_model,
        "metrics_data": metrics_data,
        "feature_names": feature_names,
        "artifacts_dir": artifacts_dir,
    }


def test_app_resources_loading(app_resources):
    """Verify models, metrics, and feature lists load properly."""
    assert app_resources["prog_model"] is not None, "Progression model failed to load"
    assert app_resources["scr_model"] is not None, "Screening model failed to load"
    assert "subject_wise_cv" in app_resources["metrics_data"], "Metrics data missing subject_wise_cv"
    assert len(app_resources["feature_names"]) > 50, "Expected >50 engineered progression features"


def test_screening_end_to_end_on_sample_audio(app_resources):
    """End-to-end test of Tab 1: extract features from sample.wav and predict calibrated probability."""
    sample_wav = Path("data/sample_audio.wav")
    assert sample_wav.is_file(), f"Sample audio missing at {sample_wav}"

    features, readable = extract_parselmouth_features(sample_wav)
    assert len(features) == 16

    scr_model = app_resources["scr_model"]
    probs = scr_model.predict_proba([features])[0]
    assert len(probs) == 2
    assert 0.0 <= probs[1] <= 1.0


def test_progression_explorer_end_to_end(app_resources):
    """End-to-end test of Tab 2: load patient trajectory and generate prediction intervals."""
    config = load_config()
    tele_path = Path(config["paths"]["processed_data_dir"]) / "telemonitoring_features.parquet"
    assert tele_path.is_file(), f"Processed features missing at {tele_path}"

    df_all = pd.read_parquet(tele_path)
    patient_df = df_all[df_all["subject#"] == 1].sort_values("test_time")

    feature_names = app_resources["feature_names"]
    X = patient_df[feature_names].values

    prog_model = app_resources["prog_model"]
    point, lower, upper = prog_model.predict_intervals(X)

    assert len(point) == len(patient_df)
    assert (lower <= upper).all(), "Lower interval must not exceed upper interval"
    assert not pd.isna(point).any(), "Point predictions must not contain NaNs"
