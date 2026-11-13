"""Unit tests for standardized audio feature extraction using synthetic signals."""
from pathlib import Path
import tempfile
import numpy as np
import pytest
import soundfile as sf

from src.features.audio import FEATURE_NAMES, extract_parselmouth_features


@pytest.fixture
def synthetic_voiced_wav():
    """Generate a clean synthetic harmonic phonation at 220 Hz."""
    sr = 44100
    duration = 2.5
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Fundamental 220 Hz + 2nd & 3rd harmonics + subtle vibrato
    freq = 220.0 + 1.5 * np.sin(2 * np.pi * 5 * t)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    signal = 0.6 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, signal, sr)
        path = Path(f.name)
    yield path
    if path.exists():
        path.unlink()


@pytest.fixture
def synthetic_silent_wav():
    """Generate 2 seconds of pure digital silence."""
    sr = 44100
    duration = 2.0
    signal = np.zeros(int(sr * duration), dtype=np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, signal, sr)
        path = Path(f.name)
    yield path
    if path.exists():
        path.unlink()


@pytest.fixture
def synthetic_short_wav():
    """Generate 0.3 seconds of audio (below minimum threshold)."""
    sr = 44100
    signal = np.random.randn(int(sr * 0.3)).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, signal, sr)
        path = Path(f.name)
    yield path
    if path.exists():
        path.unlink()


def test_synthetic_voiced_feature_extraction(synthetic_voiced_wav):
    """Verify feature extraction on synthetic harmonic tone."""
    features, readable = extract_parselmouth_features(synthetic_voiced_wav)
    assert len(features) == 16, f"Expected 16 features, got {len(features)}"
    assert len(features) == len(FEATURE_NAMES)

    # Check that fundamental frequency (Fo) is around 220 Hz (+/- 5 Hz)
    fo = features[0]
    assert 215.0 <= fo <= 225.0, f"Expected Fo ~ 220 Hz, got {fo:.2f} Hz"

    # Check that jitter and shimmer are well-behaved
    jitter = features[3]
    shimmer = features[8]
    assert jitter >= 0.0, "Jitter cannot be negative"
    assert shimmer >= 0.0, "Shimmer cannot be negative"

    # Check readable dictionary
    assert "Fundamental Frequency (Fo)" in readable
    assert "Harmonic-to-Noise Ratio (HNR)" in readable


def test_synthetic_silent_audio_raises_error(synthetic_silent_wav):
    """Silent audio should raise descriptive ValueError."""
    with pytest.raises(ValueError, match="No voiced speech detected"):
        extract_parselmouth_features(synthetic_silent_wav)


def test_short_audio_raises_error(synthetic_short_wav):
    """Audio shorter than minimum duration should raise descriptive ValueError."""
    with pytest.raises(ValueError, match="Audio duration is too short"):
        extract_parselmouth_features(synthetic_short_wav)
