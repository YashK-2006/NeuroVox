"""Signal view, glottal pulse tracking, and cycle-by-cycle perturbation analysis.

Provides high-resolution acoustic signal inspection:
- Full waveform inspection.
- Glottal pulse detection via Praat PointProcess.
- Adjustable zoom window (default 40 ms) with overlaid pulse markers.
- Cycle-by-cycle period perturbation (period vs. cycle).
- Cycle-by-cycle peak amplitude perturbation (amplitude vs. cycle).
- Metrics panel linked strictly to src.features.audio (single source of truth).
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import parselmouth
from parselmouth.praat import call

from src.features.audio import FEATURE_NAMES, extract_parselmouth_features
from src.utils.logging import get_logger

logger = get_logger("features.signal_view")


@dataclass
class SignalViewData:
    """Encapsulates full waveform, detected glottal pulses, and cycle perturbation metrics."""

    times: np.ndarray
    amplitudes: np.ndarray
    sampling_rate: int
    duration: float
    pulse_times: np.ndarray
    cycle_indices: np.ndarray
    cycle_periods_ms: np.ndarray
    cycle_peak_amps: np.ndarray
    mean_f0: float
    jitter_local_pct: float
    shimmer_local: float
    hnr_db: float
    features_dict: Dict[str, float]
    summary_dict: Dict[str, str]


def analyze_signal_view(
    audio_input: Union[str, Path, parselmouth.Sound],
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
) -> SignalViewData:
    """Extract waveform, glottal pulse timestamps, and cycle perturbations.

    Parameters
    ----------
    audio_input : Union[str, Path, parselmouth.Sound]
        Audio file path or existing parselmouth.Sound instance.
    pitch_floor : float, default=75.0
        Minimum pitch search boundary in Hz.
    pitch_ceiling : float, default=500.0
        Maximum pitch search boundary in Hz.

    Returns
    -------
    SignalViewData
        Structured dataclass containing arrays for plotting and clinical metrics.
    """
    if isinstance(audio_input, parselmouth.Sound):
        sound = audio_input
    else:
        sound = parselmouth.Sound(str(audio_input))

    sampling_rate = int(sound.sampling_frequency)
    duration = float(sound.get_total_duration())
    times = sound.xs()
    amplitudes = sound.values[0]

    # Extract 16 clinical features using the canonical source of truth
    feat_vec, summary_dict = extract_parselmouth_features(
        audio_input, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling
    )
    features_dict = dict(zip(FEATURE_NAMES, feat_vec.tolist()))

    # Extract Glottal Pulses via Praat PointProcess
    pp = call(sound, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling)
    n_pulses = int(call(pp, "Get number of points"))

    if n_pulses >= 2:
        pulse_times = np.array([call(pp, "Get time from index", i + 1) for i in range(n_pulses)])
        cycle_periods_ms = (pulse_times[1:] - pulse_times[:-1]) * 1000.0
        cycle_indices = np.arange(1, len(cycle_periods_ms) + 1)

        # Compute peak amplitude in each cycle [pulse_times[k], pulse_times[k+1]]
        cycle_peak_amps = []
        for i in range(len(pulse_times) - 1):
            t_start = pulse_times[i]
            t_end = pulse_times[i + 1]
            idx_start = max(0, np.searchsorted(times, t_start))
            idx_end = min(len(times), np.searchsorted(times, t_end))
            if idx_end > idx_start:
                cycle_peak_amps.append(float(np.max(np.abs(amplitudes[idx_start:idx_end]))))
            else:
                cycle_peak_amps.append(0.0)
        cycle_peak_amps = np.array(cycle_peak_amps)
    else:
        pulse_times = np.array([], dtype=float)
        cycle_indices = np.array([], dtype=int)
        cycle_periods_ms = np.array([], dtype=float)
        cycle_peak_amps = np.array([], dtype=float)

    return SignalViewData(
        times=times,
        amplitudes=amplitudes,
        sampling_rate=sampling_rate,
        duration=duration,
        pulse_times=pulse_times,
        cycle_indices=cycle_indices,
        cycle_periods_ms=cycle_periods_ms,
        cycle_peak_amps=cycle_peak_amps,
        mean_f0=features_dict.get("MDVP:Fo(Hz)", 0.0),
        jitter_local_pct=features_dict.get("MDVP:Jitter(%)", 0.0) * 100.0,
        shimmer_local=features_dict.get("MDVP:Shimmer", 0.0),
        hnr_db=features_dict.get("HNR", 0.0),
        features_dict=features_dict,
        summary_dict=summary_dict,
    )


def get_zoom_window(
    signal_data: SignalViewData,
    center_time_sec: Optional[float] = None,
    window_ms: float = 40.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a windowed slice of the waveform and glottal pulses for detailed visualization.

    Parameters
    ----------
    signal_data : SignalViewData
        Output from analyze_signal_view.
    center_time_sec : Optional[float]
        Center timestamp of the zoom window in seconds. If None, uses recording midpoint.
    window_ms : float, default=40.0
        Window width in milliseconds (default 40 ms).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        - zoom_times (seconds)
        - zoom_amplitudes
        - zoom_pulses (pulse timestamps within the window)
    """
    total_dur = signal_data.duration
    if center_time_sec is None:
        center_time_sec = total_dur / 2.0

    half_win_sec = (window_ms / 1000.0) / 2.0
    t_min = max(0.0, center_time_sec - half_win_sec)
    t_max = min(total_dur, center_time_sec + half_win_sec)

    mask = (signal_data.times >= t_min) & (signal_data.times <= t_max)
    zoom_times = signal_data.times[mask]
    zoom_amplitudes = signal_data.amplitudes[mask]

    pulse_mask = (signal_data.pulse_times >= t_min) & (signal_data.pulse_times <= t_max)
    zoom_pulses = signal_data.pulse_times[pulse_mask]

    return zoom_times, zoom_amplitudes, zoom_pulses
