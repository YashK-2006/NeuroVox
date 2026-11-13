"""Unit tests for Track A progression modeling, baselines, and uncertainty."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.baselines import (
    LinearExtrapolationBaseline,
    LinearMixedEffectsBaseline,
    MeanBaseline,
    PersistenceBaseline,
    create_ridge_pipeline,
)
from src.models.progression import (
    QuantileProgressionEnsemble,
    build_lightgbm_pipeline,
    build_random_forest_pipeline,
)
from src.utils.config import load_config
from src.utils.metrics import compute_regression_metrics, compute_interval_coverage


@pytest.fixture(scope="module")
def sample_data():
    config = load_config()
    raw_path = Path(config["paths"]["telemonitoring_raw"])
    df = pd.read_csv(raw_path)
    # Take 2 subjects for fast unit test execution
    sub_df = df[df["subject#"].isin([1, 2])].copy()
    sub_df["days_since_baseline"] = sub_df["test_time"] - sub_df["test_time"].min()
    return sub_df


def test_mean_and_persistence_baselines(sample_data):
    """Verify mean and persistence baselines."""
    s1 = sample_data[sample_data["subject#"] == 1]
    y = s1["motor_UPDRS"].values
    X = s1[["age", "PPE", "HNR"]].values

    mb = MeanBaseline().fit(X, y)
    preds_m = mb.predict(X)
    assert len(preds_m) == len(y)
    assert np.allclose(preds_m, np.mean(y))

    pb = PersistenceBaseline().fit(X, y)
    preds_p = pb.predict_subject_series(s1, target_col="motor_UPDRS")
    assert len(preds_p) == len(y)
    assert not np.isnan(preds_p).any()
    # Check that persistence error is small on smooth interpolated UPDRS
    metrics = compute_regression_metrics(y, preds_p)
    assert metrics["mae"] < 1.0


def test_linear_mixed_effects_baseline(sample_data):
    """Verify Linear Mixed Effects baseline fits and predicts on subject data."""
    train_df = sample_data[sample_data["subject#"] == 1].copy()
    test_df = sample_data[sample_data["subject#"] == 2].copy()

    lmm = LinearMixedEffectsBaseline().fit(train_df, target_col="motor_UPDRS")
    preds = lmm.predict(test_df)
    assert len(preds) == len(test_df)
    assert not np.isnan(preds).any()


def test_quantile_progression_ensemble(sample_data):
    """Verify QuantileProgressionEnsemble produces calibrated interval bounds."""
    X = sample_data[["age", "PPE", "HNR", "RPDE"]].values
    y = sample_data["motor_UPDRS"].values
    groups = sample_data["subject#"].values

    qe = QuantileProgressionEnsemble(base_params={"n_estimators": 20, "max_depth": 3}, random_state=42)
    qe.fit(X, y, groups=groups)
    point, lower, upper = qe.predict_intervals(X)

    assert len(point) == len(y)
    assert (lower <= upper).all(), "Lower quantile bound must not exceed upper quantile bound"
    coverage = compute_interval_coverage(y, lower, upper)
    assert coverage > 0.0, "Coverage should be positive"


def test_subject_grouped_conformal_predictor(sample_data):
    """Verify SubjectGroupedConformalPredictor fits with calibration and returns valid margins."""
    from src.models.progression import SubjectGroupedConformalPredictor
    X = sample_data[["age", "PPE", "HNR", "RPDE"]].values
    y = sample_data["motor_UPDRS"].values
    groups = sample_data["subject#"].values

    cp = SubjectGroupedConformalPredictor(base_params={"n_estimators": 15, "max_depth": 3}, alpha=0.10, random_state=42)
    cp.fit_with_grouped_calibration(X, y, groups, calib_fraction=0.5)
    assert cp.conformal_margin_ > 0.0, "Conformal margin must be positive"

    point, lower, upper = cp.predict_intervals(X)
    assert len(point) == len(y)
    assert np.allclose(upper - lower, 2 * cp.conformal_margin_)


def test_artifacts_existence():
    """Verify Phase 3 artifacts were successfully generated and are valid."""
    config = load_config()
    artifacts_dir = Path(config["paths"]["artifacts_dir"])

    metrics_path = artifacts_dir / "metrics.json"
    model_path = artifacts_dir / "progression_model.joblib"
    features_path = artifacts_dir / "progression_features.json"

    assert metrics_path.is_file(), f"Metrics JSON missing at {metrics_path}"
    assert model_path.is_file(), f"Model artifact missing at {model_path}"
    assert features_path.is_file(), f"Feature list missing at {features_path}"

    with open(metrics_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    assert "subject_wise_cv" in m
    assert "temporal_forward_chaining" in m
    assert "t2_forecast_28d" in m

    loaded_model = joblib.load(model_path)
    assert hasattr(loaded_model, "predict_intervals")

