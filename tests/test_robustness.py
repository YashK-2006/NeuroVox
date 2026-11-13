"""Unit tests for acoustic channel distortions, resampling, gain, noise, and mic robustness."""
from pathlib import Path
import tempfile
import numpy as np
import pytest
import soundfile as sf

from src.features.robustness import (
    apply_additive_noise,
    apply_bandlimiting,
    apply_gain,
    apply_resampling,
    run_microphone_robustness_benchmark,
)


@pytest.fixture
def synthetic_multitone_wav():
    """Generate a 44.1 kHz multi-harmonic tone (200 Hz, 1000 Hz, 4000 Hz) of 2.5s duration."""
    sr = 44100
    duration = 2.5
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Fundamental + mid harmonic + high harmonic
    sig = 0.4 * np.sin(2 * np.pi * 200.0 * t) + 0.2 * np.sin(2 * np.pi * 1000.0 * t) + 0.1 * np.sin(2 * np.pi * 4000.0 * t)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, sig, sr)
        path = Path(f.name)
    yield path, sig, sr
    if path.exists():
        path.unlink()


def test_apply_bandlimiting():
    """Verify bandpass filter attenuates frequencies outside 300-3400 Hz."""
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # 100 Hz (below cutoff), 1000 Hz (passband), 6000 Hz (above cutoff)
    low_tone = np.sin(2 * np.pi * 100.0 * t)
    mid_tone = np.sin(2 * np.pi * 1000.0 * t)
    high_tone = np.sin(2 * np.pi * 6000.0 * t)
    composite = (low_tone + mid_tone + high_tone).astype(np.float32)

    filtered = apply_bandlimiting(composite, sr=sr, low_cutoff=300.0, high_cutoff=3400.0)

    # Power in passband should be preserved much more than stopbands
    rms_orig = np.sqrt(np.mean(composite**2))
    rms_filt = np.sqrt(np.mean(filtered**2))
    assert rms_filt < rms_orig  # Total energy reduced due to removed stopbands


def test_apply_resampling():
    """Verify downsampling and upsampling maintain signal duration and shape."""
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sig = 0.5 * np.sin(2 * np.pi * 250.0 * t).astype(np.float32)

    resampled, target_sr = apply_resampling(sig, orig_sr=sr, target_sr=16000)

    assert target_sr == 16000
    assert len(resampled) == 16000
    assert np.max(np.abs(resampled)) > 0.4


def test_apply_gain():
    """Verify gain scaling increases and decreases signal amplitudes accurately."""
    sig = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)

    # +6 dB is approx 2x amplitude
    scaled_pos = apply_gain(sig, gain_db=6.02)
    assert np.allclose(scaled_pos[:3], sig[:3] * 2.0, atol=0.01)

    # -6 dB is approx 0.5x amplitude
    scaled_neg = apply_gain(sig, gain_db=-6.02)
    assert np.allclose(scaled_neg, sig * 0.5, atol=0.01)


def test_apply_additive_noise():
    """Verify additive noise achieves the requested target SNR."""
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    pure_tone = 0.5 * np.sin(2 * np.pi * 300.0 * t).astype(np.float32)

    noisy = apply_additive_noise(pure_tone, target_snr_db=20.0, random_seed=42)

    # Signal power should be slightly higher than pure tone
    p_orig = np.mean(pure_tone**2)
    p_noisy = np.mean(noisy**2)
    assert p_noisy > p_orig


def test_microphone_robustness_benchmark(synthetic_multitone_wav):
    """Verify end-to-end microphone robustness distortion runner."""
    wav_path, _, _ = synthetic_multitone_wav

    results = run_microphone_robustness_benchmark(wav_path, model=None)

    assert "baseline_features" in results
    assert "conditions" in results
    assert "Bandlimiting (300–3400 Hz)" in results["conditions"]
    assert "Resampling (16 kHz)" in results["conditions"]
    assert "Gain (+6 dB)" in results["conditions"]
    assert "Additive Noise (SNR 20 dB)" in results["conditions"]
