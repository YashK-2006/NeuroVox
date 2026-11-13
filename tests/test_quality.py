"""Unit tests for audio quality screening, digital clipping, SNR, and duration checks."""
from pathlib import Path
import tempfile
import numpy as np
import pytest
import soundfile as sf

from src.features.quality import QualityStatus, check_audio_quality


@pytest.fixture
def clean_phonation_wav():
    """Generate 3.5s clean voiced tone at 44.1 kHz."""
    sr = 44100
    duration = 3.5
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Voiced tone with low noise
    signal = 0.5 * np.sin(2 * np.pi * 220.0 * t) + 0.005 * np.random.randn(len(t))

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, signal, sr)
        path = Path(f.name)
    yield path
    if path.exists():
        path.unlink()


def test_clean_audio_passes_quality_check(clean_phonation_wav):
    """Verify that a compliant sustained phonation produces QualityStatus.PASS."""
    report = check_audio_quality(clean_phonation_wav)

    assert report.status == QualityStatus.PASS
    assert report.is_acceptable is True
    assert report.sampling_rate == 44100
    assert 3.4 <= report.duration_sec <= 3.6
    assert report.clipping_ratio < 0.0001
    assert report.estimated_snr_db > 20.0
    assert report.voiced_fraction > 0.8
    assert len(report.rejection_reasons) == 0


def test_short_audio_rejection():
    """Verify that audio under 0.8s is strictly rejected."""
    sr = 44100
    duration = 0.4  # Too short
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = 0.5 * np.sin(2 * np.pi * 220.0 * t)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, signal, sr)
        path = Path(f.name)

    try:
        report = check_audio_quality(path)
        assert report.status == QualityStatus.REJECT
        assert report.is_acceptable is False
        assert any("short" in r.lower() for r in report.rejection_reasons)
    finally:
        if path.exists():
            path.unlink()


def test_clipped_audio_rejection():
    """Verify that severe digital clipping (>2% saturated samples) is rejected."""
    sr = 44100
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Overdriven signal saturated to 1.0
    signal = np.clip(3.0 * np.sin(2 * np.pi * 220.0 * t), -1.0, 1.0)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, signal, sr)
        path = Path(f.name)

    try:
        report = check_audio_quality(path)
        assert report.status == QualityStatus.REJECT
        assert report.is_acceptable is False
        assert report.clipping_ratio > 0.05
        assert any("clipping" in r.lower() for r in report.rejection_reasons)
    finally:
        if path.exists():
            path.unlink()


def test_silent_audio_rejection():
    """Verify that pure digital silence is rejected for lack of voicing."""
    sr = 44100
    duration = 3.0
    signal = np.zeros(int(sr * duration), dtype=np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, signal, sr)
        path = Path(f.name)

    try:
        report = check_audio_quality(path)
        assert report.status == QualityStatus.REJECT
        assert report.is_acceptable is False
        assert any("voiced" in r.lower() or "snr" in r.lower() for r in report.rejection_reasons)
    finally:
        if path.exists():
            path.unlink()


def test_suboptimal_sampling_rate_warning():
    """Verify that 16 kHz sampling rate generates a warning."""
    sr = 16000
    duration = 3.5
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = 0.5 * np.sin(2 * np.pi * 220.0 * t)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, signal, sr)
        path = Path(f.name)

    try:
        report = check_audio_quality(path)
        # Should be WARN, not REJECT, since 16 kHz is usable but below 22.05 kHz standard
        assert report.status == QualityStatus.WARN
        assert report.is_acceptable is True
        assert any("22.05" in w for w in report.warnings)
    finally:
        if path.exists():
            path.unlink()
