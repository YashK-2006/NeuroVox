"""Unit tests for Phase C longitudinal features, patient store, CUSUM, drift, and PDF reports."""
from datetime import datetime
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import pytest

from src.data.patient_store import (
    compute_time_aware_features_from_history,
    export_patient_history_csv,
    get_patient_history,
    init_patient_db,
    save_patient_visit,
)
from src.features.audio import FEATURE_NAMES
from src.features.cusum import run_cusum_change_detector
from src.features.drift import ReferenceDistributionProfile
from src.reports.pdf_report import generate_patient_pdf_report


def test_patient_store_lifecycle():
    """Test SQLite patient store creation, visit saving, feature computation, and CSV export."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test_patients.db"
        init_patient_db(db_path)

        bio1 = {f: 0.01 for f in FEATURE_NAMES}
        bio1["MDVP:Fo(Hz)"] = 120.0
        bio1["HNR"] = 24.0

        # Save visit 1
        row_id_1 = save_patient_visit(
            patient_id="SUBJ-999",
            visit_date="2026-01-01T10:00:00",
            biomarkers=bio1,
            quality_status="PASS",
            predicted_updrs=22.0,
            db_path=db_path,
        )
        assert row_id_1 == 1

        # Save visit 2 (7 days later)
        bio2 = dict(bio1)
        bio2["HNR"] = 20.0  # decrease HNR
        row_id_2 = save_patient_visit(
            patient_id="SUBJ-999",
            visit_date="2026-01-08T10:00:00",
            biomarkers=bio2,
            quality_status="PASS",
            predicted_updrs=23.5,
            db_path=db_path,
        )
        assert row_id_2 == 2

        # Retrieve history
        history = get_patient_history("SUBJ-999", db_path=db_path)
        assert len(history) == 2
        assert history["patient_id"].iloc[0] == "SUBJ-999"
        assert history["days_since_baseline"].iloc[1] == pytest.approx(7.0, abs=0.1)

        # Compute time-aware features from history
        bio3 = dict(bio2)
        feats = compute_time_aware_features_from_history(
            patient_id="SUBJ-999",
            new_biomarkers=bio3,
            new_visit_date="2026-01-15T10:00:00",
            db_path=db_path,
        )
        assert "days_since_baseline" in feats
        assert feats["days_since_baseline"] == pytest.approx(14.0, abs=0.1)
        assert "HNR_lag1" in feats
        assert feats["HNR_lag1"] == pytest.approx(20.0)

        # Export CSV
        csv_path = Path(tmp_dir) / "export_test.csv"
        exported = export_patient_history_csv("SUBJ-999", out_path=csv_path, db_path=db_path)
        assert exported.is_file()
        exported_df = pd.read_csv(exported)
        assert len(exported_df) == 2


def test_cusum_change_detector_stability_and_alert():
    """Test that CUSUM does not fire on stationary series, but fires on sustained deterioration."""
    np.random.seed(0)
    # Stationary stable series
    steady_series = 0.20 + np.random.normal(0, 0.01, size=16)
    res_stable = run_cusum_change_detector(
        steady_series, biomarker_name="PPE", decision_threshold_h=4.0, baseline_n_samples=8
    )
    assert not res_stable.alarm_active
    assert res_stable.stated_false_alarm_rate == 0.048
    assert "Normal Stability" in res_stable.alarm_summary

    # Deteriorating series (shift upwards after observation 8)
    deteriorating_series = np.copy(steady_series)
    deteriorating_series[8:] += 0.05  # upward deterioration shift (> 5 standard deviations)
    res_alert = run_cusum_change_detector(
        deteriorating_series, biomarker_name="PPE", decision_threshold_h=4.0, baseline_n_samples=8
    )
    assert res_alert.alarm_active
    assert res_alert.alarm_direction == "UPWARD_DETERIORATION"
    assert res_alert.alarm_index is not None
    assert res_alert.alarm_index >= 8
    assert "CUSUM Trend Alert" in res_alert.alarm_summary


def test_feature_drift_profile_and_out_of_range():
    """Test distribution profiling, range violation detection, and batch PSI."""
    np.random.seed(42)
    ref_data = {
        "PPE": np.random.normal(0.2, 0.05, size=200),
        "HNR": np.random.normal(22.0, 3.0, size=200),
        "RPDE": np.random.normal(0.5, 0.08, size=200),
        "Jitter(%)": np.random.normal(0.005, 0.001, size=200),
    }
    ref_df = pd.DataFrame(ref_data)
    profile = ReferenceDistributionProfile(ref_df, feature_names=list(ref_data.keys()))

    # In-range normal observation
    normal_obs = {"PPE": 0.21, "HNR": 21.5, "RPDE": 0.49, "Jitter(%)": 0.0048}
    report_normal = profile.check_single_recording(normal_obs)
    assert report_normal.overall_status == "NORMAL"
    assert not report_normal.has_out_of_range_warnings

    # Extreme outlier observation
    outlier_obs = {"PPE": 0.95, "HNR": 2.0, "RPDE": 0.50, "Jitter(%)": 0.005}
    report_outlier = profile.check_single_recording(outlier_obs)
    assert report_outlier.overall_status in ["MODERATE_DRIFT", "SEVERE_DRIFT"]
    assert report_outlier.has_out_of_range_warnings
    assert "PPE" in report_outlier.drifted_feature_names

    # Batch PSI and KS test
    batch_df = pd.DataFrame({
        "PPE": np.random.normal(0.4, 0.05, size=50),  # shifted
        "HNR": np.random.normal(22.0, 3.0, size=50),  # unshifted
    })
    psi_dict, ks_dict = profile.compute_batch_psi_ks(batch_df)
    assert "PPE" in psi_dict
    assert psi_dict["PPE"] > 0.25  # Significant PSI drift
    assert ks_dict["PPE"] < 0.01  # KS test rejects equality of distributions


def test_pdf_report_generation():
    """Test that patient PDF report generates valid non-empty PDF bytes."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_pdf = Path(tmp_dir) / "test_report.pdf"
        pdf_bytes = generate_patient_pdf_report(
            patient_id="PT-VAL-01",
            visit_date=datetime.now(),
            current_prediction=25.4,
            forecast_28d=26.2,
            conformal_lower=20.1,
            conformal_upper=31.8,
            measured_coverage_pct=80.5,
            nominal_coverage_pct=90.0,
            quality_status="PASS",
            cusum_alarm=False,
            drift_status="NORMAL",
            output_path=out_pdf,
        )
        assert len(pdf_bytes) > 10000
        assert out_pdf.is_file()
        assert out_pdf.stat().st_size > 10000
        # Check PDF header bytes "%PDF-"
        assert pdf_bytes[:5] == b"%PDF-"
