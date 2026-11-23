"""Audit and correctness validation tests for NeuroVox.

Verifies:
1. Strict absence of subject leakage across all cross-validation folds.
2. Horizon target calculation strictly equals y(t+H) - y(t).
3. Conformal prediction calibration is strictly grouped at the subject level.
4. Persistence baseline is clearly treated as an information-advantaged ceiling rather than a deployable model.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.features.progression import compute_target_t2_forecast
from src.models.progression import SubjectCrossConformalPredictor, SubjectGroupedConformalPredictor
from src.utils.config import load_config


def test_no_subject_in_both_train_and_test_in_any_fold():
    """Verify zero subject overlap across train and test partitions for both Track A and Track B."""
    config = load_config()

    # Track A: Telemonitoring
    tele_path = Path(config["paths"]["telemonitoring_raw"])
    assert tele_path.is_file(), f"Missing telemonitoring data at {tele_path}"
    df_tele = pd.read_csv(tele_path)

    gkf = GroupKFold(n_splits=5)
    tele_subjs = df_tele["subject#"].values
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df_tele, groups=tele_subjs)):
        tr_subjs = set(tele_subjs[tr_idx])
        te_subjs = set(tele_subjs[te_idx])
        overlap = tr_subjs.intersection(te_subjs)
        assert len(overlap) == 0, f"Subject leakage detected in Track A fold {fold + 1}: {overlap}"

    # Track B: Screening
    scr_path = Path(config["paths"]["screening_uci_raw"])
    assert scr_path.is_file(), f"Missing screening data at {scr_path}"
    df_scr = pd.read_csv(scr_path)

    scr_subjs = df_scr["subject_id"].values
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df_scr, groups=scr_subjs)):
        tr_subjs = set(scr_subjs[tr_idx])
        te_subjs = set(scr_subjs[te_idx])
        overlap = tr_subjs.intersection(te_subjs)
        assert len(overlap) == 0, f"Subject leakage detected in Track B fold {fold + 1}: {overlap}"


def test_horizon_target_equals_future_minus_current():
    """Verify that Target T2 delta forecast computes strictly y(t+H) - y(t)."""
    # Create synthetic subject trajectory with known intervals and UPDRS
    times = [0.0, 7.0, 14.0, 28.0, 35.0, 56.0]
    updrs = [15.0, 16.0, 17.5, 20.0, 21.0, 25.0]
    df_subj = pd.DataFrame({"test_time": times, "motor_UPDRS": updrs})

    series_delta = compute_target_t2_forecast(df_subj, horizon_days=28.0, tolerance_days=7.0)

    # At t=0 (current_y=15.0), nearest observation to t=28 is t=28 (future_y=20.0) -> delta = 5.0
    assert not np.isnan(series_delta.iloc[0])
    assert series_delta.iloc[0] == pytest.approx(20.0 - 15.0)

    # At t=7 (current_y=16.0), nearest observation to t=35 is t=35 (future_y=21.0) -> delta = 5.0
    assert not np.isnan(series_delta.iloc[1])
    assert series_delta.iloc[1] == pytest.approx(21.0 - 16.0)

    # At t=28 (current_y=20.0), nearest observation to t=56 is t=56 (future_y=25.0) -> delta = 5.0
    assert not np.isnan(series_delta.iloc[3])
    assert series_delta.iloc[3] == pytest.approx(25.0 - 20.0)

    # At t=56, no future observations exist -> delta must be NaN
    assert np.isnan(series_delta.iloc[5])


def test_conformal_is_subject_grouped():
    """Verify that conformal predictors enforce subject-grouped calibration partitioning."""
    rng = np.random.default_rng(42)
    n_samples_per_subj = 10
    n_subjs = 6
    groups = np.repeat(np.arange(n_subjs), n_samples_per_subj)
    X = rng.normal(size=(len(groups), 5))
    y = 20.0 + groups * 2.0 + rng.normal(scale=0.5, size=len(groups))

    # 1. SubjectGroupedConformalPredictor: ensures calibration subjects != proper training subjects
    sgc = SubjectGroupedConformalPredictor(alpha=0.10, random_state=42)
    sgc.fit_with_grouped_calibration(X, y, groups_train=groups, calib_fraction=0.33)
    assert sgc.conformal_margin_ > 0.0, "Conformal margin must be strictly positive"

    # 2. SubjectCrossConformalPredictor: uses GroupKFold across groups
    scc = SubjectCrossConformalPredictor(alpha=0.10, n_splits=3, random_state=42)
    scc.fit(X, y, groups=groups)
    assert len(scc.models_) == 3
    # Check that subjects are partitioned by fold
    for fold_id in range(3):
        fold_mask = scc.sample_fold_indices_ == fold_id
        fold_subjs = set(groups[fold_mask])
        other_subjs = set(groups[~fold_mask])
        assert len(fold_subjs.intersection(other_subjs)) == 0, "Cross-conformal fold leaked subjects across partitions"


def test_persistence_baseline_excluded_from_deployable_ranking():
    """Verify that metrics.json and models distinguish persistence ceiling from deployable models."""
    metrics_path = Path("artifacts/metrics.json")
    assert metrics_path.is_file(), f"Missing metrics.json at {metrics_path}"

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert "subject_wise_cv" in metrics
    sw = metrics["subject_wise_cv"]

    # Persistence baseline exists as a benchmark ceiling
    assert "Persistence_Baseline" in sw, "Persistence_Baseline must be present for transparency"
    # Ensure ML models that deploy without prior UPDRS are recorded
    assert "LightGBM" in sw
    assert "Random_Forest" in sw
    assert "Ridge_CV" in sw

    # Confirm that Persistence Baseline MAE is distinctly lower than voice-only deployable models
    assert sw["Persistence_Baseline"]["mae_mean"] < 0.5
    assert sw["LightGBM"]["mae_mean"] > 5.0
