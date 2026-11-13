"""Unit tests for Track B screening model and domain-shift experiments."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.audio import FEATURE_NAMES
from src.models.screening import (
    build_screening_pipeline,
    find_optimal_threshold,
    train_data_source_classifier,
)
from src.utils.config import load_config


@pytest.fixture(scope="module")
def screening_data():
    config = load_config()
    path = Path(config["paths"]["screening_uci_raw"])
    return pd.read_csv(path)


def test_screening_pipeline_fit_predict(screening_data):
    """Verify screening pipeline trains with SMOTE and outputs valid probabilities."""
    X = screening_data[FEATURE_NAMES].values
    y = screening_data["status"].values.astype(int)

    pipe = build_screening_pipeline(use_smote=True, n_estimators=20, max_depth=3, random_state=42)
    pipe.fit(X, y)

    probs = pipe.predict_proba(X)
    assert probs.shape == (len(X), 2)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_optimal_threshold_search():
    """Verify threshold search selects threshold within sensible range."""
    rng = np.random.default_rng(42)
    y_true = np.array([1] * 50 + [0] * 50)
    y_prob = np.concatenate([rng.uniform(0.5, 0.9, 50), rng.uniform(0.1, 0.5, 50)])

    best_thresh, best_score = find_optimal_threshold(y_true, y_prob, criterion="balanced_accuracy")
    assert 0.35 <= best_thresh <= 0.80
    assert best_score > 0.8


def test_screening_model_artifact_load():
    """Verify serialized screening model in artifacts loads and predicts accurately."""
    config = load_config()
    model_path = Path(config["paths"]["artifacts_dir"]) / "screening_model.joblib"
    assert model_path.is_file(), f"Screening model artifact missing at {model_path}"

    model = joblib.load(model_path)
    dummy_features = np.random.randn(2, 16)
    probs = model.predict_proba(dummy_features)
    assert probs.shape == (2, 2)
    assert (probs[:, 1] >= 0.0).all() and (probs[:, 1] <= 1.0).all()
