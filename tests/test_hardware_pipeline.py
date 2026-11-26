"""Integration test for hardware-ready software pipeline and AudioSource abstraction."""
from pathlib import Path
import sqlite3
import pytest
import numpy as np
import joblib

from src.audio_source import FileSource, UsbMicSource, BrowserMicSource
from src.features.quality import check_audio_quality, QualityStatus
from src.features.audio import extract_parselmouth_features
from src.utils.config import load_config
from scripts.record_session import run_kiosk_workflow
import json


def test_file_source_ingestion():
    wav_path = Path("data/sample_audio.wav")
    assert wav_path.is_file(), "sample_audio.wav must exist"

    source = FileSource(wav_path)
    assert "sample_audio.wav" in source.source_name

    sound = source.get_sound()
    assert sound.get_total_duration() > 1.0

    samples, sr = source.get_audio_data()
    assert sr >= 16000
    assert len(samples) > 0
    assert isinstance(samples, np.ndarray)


def test_usb_mic_source_pending_hardware_guard():
    with pytest.raises(NotImplementedError) as exc_info:
        _ = UsbMicSource(device_name="hw:1,0", sample_rate=44100)
    assert "PENDING HARDWARE" in str(exc_info.value)
    assert "hardware_handoff.md" in str(exc_info.value)


def test_quality_gates_from_config():
    config = load_config()
    assert "quality_gates" in config
    assert "hardware" in config

    wav_path = Path("data/sample_audio.wav")
    source = FileSource(wav_path)
    sound = source.get_sound()

    # Default check using config
    report = check_audio_quality(sound, config=config)
    assert report.is_acceptable is True
    assert report.status in (QualityStatus.PASS, QualityStatus.WARN)


def test_full_pipeline_through_audio_source_interface(tmp_path):
    wav_path = Path("data/sample_audio.wav")
    model_path = Path("artifacts/screening_model.joblib")
    metrics_path = Path("artifacts/metrics.json")
    assert model_path.is_file(), "Track B screening model artifact must exist"

    source = FileSource(wav_path)
    test_db = tmp_path / "test_kiosk.db"
    model = joblib.load(model_path)
    threshold = json.loads(metrics_path.read_text())["track_b_screening"]["mean_nested_threshold"]

    result = run_kiosk_workflow(
        source=source,
        patient_id=42,
        db_path=test_db,
        screening_model=model,
        threshold=threshold,
    )

    assert result["status"] == "SUCCESS"
    assert result["patient_id"] == 42
    assert result["pd_probability"] is not None
    assert 0.0 <= result["pd_probability"] <= 1.0
    assert result["prediction"] in (0, 1)

    # Verify SQLite entry
    with sqlite3.connect(test_db) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT patient_id, source_name, quality_status, pd_probability FROM kiosk_sessions")
        rows = cursor.fetchall()
        assert len(rows) == 1
        assert rows[0][0] == 42
        assert "sample_audio.wav" in rows[0][1]
        assert rows[0][2] == "PASS"
        assert rows[0][3] is not None
