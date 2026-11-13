"""Unit tests for time-aware progression feature engineering and causality verification."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.features.progression import (
    engineer_progression_features,
    compute_causal_lags,
    compute_causal_rolling_stats,
    compute_causal_baseline_delta,
    compute_causal_cumulative_slopes,
    compute_target_t2_forecast,
    compute_target_t3_progression_class,
)
from src.utils.config import load_config


@pytest.fixture(scope="module")
def tele_df():
    config = load_config()
    path = Path(config["paths"]["telemonitoring_raw"])
    return pd.read_csv(path)


def test_no_future_leakage(tele_df):
    """Rigorous causal test: modifying or adding future data MUST NOT alter past feature values."""
    subj_df = tele_df[tele_df["subject#"] == 1].sort_values("test_time").reset_index(drop=True)
    assert len(subj_df) >= 100, "Subject 1 should have >= 100 rows"

    # Truncate to first 40 visits
    k = 40
    past_only_df = subj_df.iloc[:k].copy()
    features_past_only = engineer_progression_features(past_only_df)

    # Full subject dataset
    features_full = engineer_progression_features(subj_df)

    # Create perturbed version with extreme future distortions after visit k
    perturbed_df = subj_df.copy()
    feature_cols = [
        "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
        "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA",
        "NHR", "HNR", "RPDE", "DFA", "PPE"
    ]
    # Multiply future voice measurements by 1000
    perturbed_df.loc[k:, feature_cols] = perturbed_df.loc[k:, feature_cols] * 1000.0
    features_perturbed = engineer_progression_features(perturbed_df)

    # Inspect all engineered feature columns (excluding targets)
    engineered_cols = [
        c for c in features_full.columns
        if ("lag" in c or "roll" in c or "delta_base" in c or "slope_sofar" in c or c == "days_since_baseline")
    ]
    assert len(engineered_cols) > 0, "No engineered columns detected"

    for col in engineered_cols:
        # Comparison 1: Past-only vs Full
        past_vals = features_past_only[col].values
        full_vals_up_to_k = features_full[col].iloc[:k].values
        np.testing.assert_allclose(
            past_vals,
            full_vals_up_to_k,
            rtol=1e-7,
            atol=1e-9,
            err_msg=f"Future leakage detected in column {col} between past-only and full dataset!"
        )

        # Comparison 2: Full vs Perturbed (with future extreme values)
        perturbed_vals_up_to_k = features_perturbed[col].iloc[:k].values
        np.testing.assert_allclose(
            full_vals_up_to_k,
            perturbed_vals_up_to_k,
            rtol=1e-7,
            atol=1e-9,
            err_msg=f"Future perturbation leaked into past records for column {col}!"
        )


def test_t2_forecast_construction(tele_df):
    """Verify that T2 forecast delta correctly measures future motor_UPDRS changes."""
    subj_df = tele_df[tele_df["subject#"] == 1].sort_values("test_time").reset_index(drop=True)
    t2_series = compute_target_t2_forecast(subj_df, horizon_days=28.0, tolerance_days=7.0)

    # First few observations should have non-NaN forecasts
    assert not np.isnan(t2_series.iloc[0]), "First observation should have a 28-day forecast"
    # Observations near the end of study must have NaN (since no t + 28 exists)
    assert np.isnan(t2_series.iloc[-1]), "Last observation must have NaN for 28-day forecast"


def test_t3_progression_class(tele_df):
    """Verify T3 fast vs slow progression class assignment."""
    row_classes, slope_df = compute_target_t3_progression_class(tele_df, slope_threshold=0.05)
    assert len(slope_df) == 42, "Expected 42 subjects in slope summary"
    assert set(row_classes.unique()).issubset({0, 1}), "Classes must be binary {0, 1}"
    assert len(row_classes) == len(tele_df), "Class series length must match input dataframe"
