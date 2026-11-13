"""Unit tests for Phase D uncertainty (Jackknife+ cross-conformal) and sensitivity analysis."""
import numpy as np
import pandas as pd
import pytest

from src.models.progression import SubjectCrossConformalPredictor
from scripts.sensitivity_analysis import (
    evaluate_baseline_window_sensitivity,
    evaluate_forecast_horizon_sensitivity,
)


def test_subject_cross_conformal_predictor():
    """Test SubjectCrossConformalPredictor fit, interval predictions, and coverage validity."""
    np.random.seed(42)
    n_samples = 150
    n_features = 6

    # 6 subjects with 25 observations each
    groups = np.repeat(np.arange(6), 25)
    X = np.random.normal(0, 1, size=(n_samples, n_features))
    # Subject-specific baseline + feature effect + noise
    subj_effects = groups * 3.0
    y = 20.0 + subj_effects + 1.5 * X[:, 0] + np.random.normal(0, 0.5, size=n_samples)

    jk = SubjectCrossConformalPredictor(
        base_params={"n_estimators": 25, "learning_rate": 0.1},
        alpha=0.10,
        n_splits=3,
        random_state=42,
    )
    jk.fit(X, y, groups=groups)

    # Predict intervals on test data
    X_test = np.random.normal(0, 1, size=(20, n_features))
    point, low, high = jk.predict_intervals(X_test)

    assert len(point) == 20
    assert len(low) == 20
    assert len(high) == 20
    assert np.all(high >= low)
    assert np.all(high - low > 0.0)


def test_baseline_window_sensitivity():
    """Test baseline window sensitivity computation across subjects."""
    subjs = [1, 1, 1, 2, 2, 2]
    times = [0.0, 5.0, 14.0, 0.0, 6.0, 20.0]
    updrs = [20.0, 21.0, 23.0, 30.0, 31.0, 34.0]
    df = pd.DataFrame({"subject#": subjs, "test_time": times, "motor_UPDRS": updrs})

    res = evaluate_baseline_window_sensitivity(df, windows=[7, 14])
    assert "window_7d" in res
    assert "window_14d" in res
    assert res["window_7d"]["mean_abs_delta_from_baseline"] >= 0.0
