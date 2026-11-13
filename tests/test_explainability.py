"""Unit tests for Phase 4 explainability and SHAP aggregations."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.explain.progression import (
    aggregate_shap_by_base_biomarker,
    aggregate_shap_by_temporal_pattern,
)
from src.utils.config import load_config


def test_shap_biomarker_aggregation():
    """Verify base biomarker aggregation logic."""
    base_biomarkers = ["PPE", "HNR", "Jitter(%)"]
    feature_names = [
        "PPE", "PPE_lag1", "PPE_roll7d_mean",
        "HNR", "HNR_delta_base",
        "Jitter(%)", "age"
    ]
    # Mock shap values: 1 sample x 7 features
    shap_vals = np.array([[1.0, 2.0, 3.0, 0.5, 0.5, 0.2, 5.0]])

    aggregated = aggregate_shap_by_base_biomarker(shap_vals, feature_names, base_biomarkers)
    assert len(aggregated) == 3
    assert aggregated["PPE"] == 6.0  # 1 + 2 + 3
    assert aggregated["HNR"] == 1.0  # 0.5 + 0.5
    assert aggregated["Jitter(%)"] == 0.2


def test_shap_temporal_pattern_aggregation():
    """Verify temporal pattern categorization logic."""
    feature_names = [
        "PPE_delta_base", "HNR_slope_sofar", "Jitter(%)_roll7d_mean",
        "Shimmer_lag1", "age", "days_since_baseline", "PPE"
    ]
    shap_vals = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]])

    pattern_series = aggregate_shap_by_temporal_pattern(shap_vals, feature_names)
    assert pattern_series["Baseline Delta (Δ from Week 1)"] == 1.0
    assert pattern_series["Cumulative Trend (OLS Slope so far)"] == 2.0
    assert pattern_series["Rolling Statistics (7d & 14d)"] == 3.0
    assert pattern_series["Lagged History (Lag-1 & Lag-2)"] == 4.0
    assert pattern_series["Demographic Covariates (Age, Sex)"] == 5.0
    assert pattern_series["Study Elapsed Time (Days from baseline)"] == 6.0
    assert pattern_series["Raw Phonations (Current visit)"] == 7.0


def test_explainability_artifacts_exist():
    """Verify all required explainability figure files were created."""
    config = load_config()
    fig_dir = Path(config["paths"]["figures_dir"])

    expected_figs = [
        "shap_summary_beeswarm.png",
        "shap_bar_importance.png",
        "shap_biomarker_aggregation.png",
        "shap_temporal_pattern_aggregation.png",
        "patient_timeline_subject_1.png",
        "patient_timeline_subject_7.png",
        "shap_vs_permutation_importance.png"
    ]
    for fig in expected_figs:
        p = fig_dir / fig
        assert p.is_file(), f"Expected explainability plot missing: {p}"

    metrics_path = Path(config["paths"]["artifacts_dir"]) / "metrics.json"
    with open(metrics_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    assert "explainability" in m
    assert "stability" in m["explainability"]
    assert m["explainability"]["stability"]["mean_spearman_rho"] > 0.6
