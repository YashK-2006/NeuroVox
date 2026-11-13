"""Unit tests for signal view, glottal pulse tracking, and synthetic jitter verification."""
from pathlib import Path
import tempfile
import numpy as np
import pytest
import soundfile as sf

from src.features.signal_view import analyze_signal_view, get_zoom_window


@pytest.fixture
def pure_sine_wav():
    """Generate 3.0s of pure 200 Hz sine wave at 44.1 kHz."""
    sr = 44100
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = 0.5 * np.sin(2 * np.pi * 200.0 * t)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, signal, sr)
        path = Path(f.name)
    yield path
    if path.exists():
        path.unlink()


@pytest.fixture
def jittered_sine_wav():
    """Generate a 200 Hz harmonic tone with ~3.0% injected period jitter."""
    sr = 44100
    duration = 3.0
    f0 = 200.0
    n_cycles = int(duration * f0)
    injected_jitter_pct = 3.0  # 3.0% period jitter

    samples = []
    for k in range(n_cycles):
        # Alternate period +3% / -3%
        jitter_factor = 1.0 + (injected_jitter_pct / 100.0) * (1 if k % 2 == 0 else -1)
        cycle_period = (1.0 / f0) * jitter_factor
        n_samples_cycle = int(round(cycle_period * sr))
        t_cycle = np.linspace(0, 1, n_samples_cycle, endpoint=False)
        cycle_signal = 0.5 * np.sin(2 * np.pi * t_cycle)
        samples.extend(cycle_signal)

    signal = np.array(samples, dtype=np.float32)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, signal, sr)
        path = Path(f.name)
    yield path, injected_jitter_pct
    if path.exists():
        path.unlink()


def test_pure_sine_near_zero_perturbation(pure_sine_wav):
    """Verify that an ideal pure sine wave exhibits near-zero jitter and shimmer."""
    data = analyze_signal_view(pure_sine_wav)

    assert data.sampling_rate == 44100
    assert 2.9 <= data.duration <= 3.1
    assert 195.0 <= data.mean_f0 <= 205.0

    # Pure tone must have negligible perturbation (< 0.05% jitter, < 0.01 shimmer)
    assert data.jitter_local_pct < 0.05, f"Expected near-zero jitter, got {data.jitter_local_pct}%"
    assert data.shimmer_local < 0.01, f"Expected near-zero shimmer, got {data.shimmer_local}"

    # Glottal pulses must be detected with ~5 ms periods (1/200 s)
    assert len(data.pulse_times) > 100
    mean_period = np.mean(data.cycle_periods_ms)
    assert 4.8 <= mean_period <= 5.2, f"Expected ~5.0 ms period, got {mean_period:.2f} ms"


def test_injected_jitter_detection(jittered_sine_wav):
    """Verify that period jitter injected into a synthetic tone is accurately recovered."""
    wav_path, injected_pct = jittered_sine_wav
    data = analyze_signal_view(wav_path)

    # Measured jitter must be close to the injected perturbation (~3%)
    assert 1.5 <= data.jitter_local_pct <= 4.5, (
        f"Injected {injected_pct}% jitter, but measured {data.jitter_local_pct:.3f}%"
    )
    assert len(data.cycle_periods_ms) > 100


def test_zoom_window_extraction(pure_sine_wav):
    """Verify adjustable zoom window correctly extracts the requested 40 ms slice."""
    data = analyze_signal_view(pure_sine_wav)

    zoom_times, zoom_amps, zoom_pulses = get_zoom_window(data, center_time_sec=1.5, window_ms=40.0)

    assert len(zoom_times) > 0
    span_ms = (zoom_times[-1] - zoom_times[0]) * 1000.0
    assert 38.0 <= span_ms <= 42.0, f"Expected ~40 ms window, got {span_ms:.2f} ms"

    # Pulse timestamps must be within the window bounds
    assert np.all(zoom_pulses >= zoom_times[0])
    assert np.all(zoom_pulses <= zoom_times[-1])
    assert len(zoom_pulses) >= 6  # At 200 Hz, 40 ms should contain ~8 pulses
