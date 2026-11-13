"""Unit and integration tests for data fetching and integrity."""
import json
from pathlib import Path
import pandas as pd
import pytest

from src.utils.config import load_config
from scripts.fetch_data import compute_sha256


@pytest.fixture(scope="module")
def config():
    return load_config()


def test_telemonitoring_data_integrity(config):
    """Verify UCI 189 telemonitoring dataset integrity and schema."""
    tele_path = Path(config["paths"]["telemonitoring_raw"])
    assert tele_path.is_file(), f"Telemonitoring raw file not found at {tele_path}"

    df = pd.read_csv(tele_path)
    assert len(df) == 5875, f"Expected 5,875 rows, got {len(df)}"
    assert df["subject#"].nunique() == 42, f"Expected 42 subjects, got {df['subject#'].nunique()}"

    expected_cols = [
        "subject#", "age", "sex", "test_time", "motor_UPDRS", "total_UPDRS",
        "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
        "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA",
        "NHR", "HNR", "RPDE", "DFA", "PPE"
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing required column: {col}"

    assert not df["motor_UPDRS"].isna().any(), "motor_UPDRS contains NaN values"
    assert not df["test_time"].isna().any(), "test_time contains NaN values"


def test_screening_uci_data_integrity(config):
    """Verify UCI 174 screening dataset integrity and subject parsing."""
    screening_path = Path(config["paths"]["screening_uci_raw"])
    assert screening_path.is_file(), f"Screening raw file not found at {screening_path}"

    df = pd.read_csv(screening_path)
    assert len(df) == 195, f"Expected 195 rows, got {len(df)}"
    assert "subject_id" in df.columns, "Parsed subject_id column missing"
    assert df["subject_id"].nunique() == 32, f"Expected 32 subjects, got {df['subject_id'].nunique()}"
    assert set(df["status"].unique()) == {0, 1}, "status target should be binary {0, 1}"


def test_manifest_checksums(config):
    """Verify manifest file matches current on-disk checksums."""
    manifest_path = Path(config["paths"]["raw_data_dir"]) / "manifest.json"
    assert manifest_path.is_file(), "data/raw/manifest.json not found"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    tele_path = Path(config["paths"]["telemonitoring_raw"])
    screening_path = Path(config["paths"]["screening_uci_raw"])

    assert compute_sha256(tele_path) == manifest["telemonitoring"]["sha256"]
    assert compute_sha256(screening_path) == manifest["screening_uci"]["sha256"]
