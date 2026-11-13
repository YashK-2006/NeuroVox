"""Standardized acoustic vocal feature extraction using Praat/Parselmouth (Track B).

Used identically during training, cross-validation, and live inference.
Includes start/end edge trimming, 70 dB intensity normalisation, and robust handling
of unvoiced, silent, or corrupted audio.
"""
from pathlib import Path
from typing import Dict, List, Tuple, Union
import numpy as np
import parselmouth

from src.utils.logging import get_logger

logger = get_logger("features.audio")

FEATURE_NAMES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR"
]

EXTENDED_FEATURE_NAMES = (
    FEATURE_NAMES
    + ["CPPS"]
    + [f"MFCC_{i}" for i in range(1, 14)]
    + [f"Delta_MFCC_{i}" for i in range(1, 14)]
)


def extract_parselmouth_features(
    audio_input: Union[str, Path, parselmouth.Sound],
    trim_start_sec: float = 0.2,
    trim_end_sec: float = 0.2,
    target_intensity_db: float = 70.0,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
    min_duration_sec: float = 0.8
) -> Tuple[np.ndarray, Dict[str, str]]:
    """Extract standardized 16 MDVP vocal features from a .wav recording.

    Parameters
    ----------
    audio_input : Union[str, Path, parselmouth.Sound]
        Path to .wav file or existing parselmouth.Sound object.
    trim_start_sec : float, default=0.2
        Seconds to trim from recording onset to remove microphone tap noise.
    trim_end_sec : float, default=0.2
        Seconds to trim from recording offset.
    target_intensity_db : float, default=70.0
        Normalized loudness in dB SPL to standardize quiet vs loud microphones.
    pitch_floor : float, default=75.0
        Minimum pitch search boundary in Hz.
    pitch_ceiling : float, default=500.0
        Maximum pitch search boundary in Hz.
    min_duration_sec : float, default=0.8
        Minimum required audio duration.

    Returns
    -------
    Tuple[np.ndarray, Dict[str, str]]
        - 16-element numpy array in standard feature order.
        - Human-readable summary dictionary of clinical acoustic biomarkers.

    Raises
    ------
    ValueError
        If the audio is too short, completely silent, or contains no voiced speech.
    """
    if isinstance(audio_input, parselmouth.Sound):
        sound = audio_input
    else:
        path = Path(audio_input)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found at: {path}")
        sound = parselmouth.Sound(str(path))

    duration = sound.get_total_duration()
    if duration < min_duration_sec:
        raise ValueError(
            f"Audio duration is too short ({duration:.2f}s). "
            f"Please provide at least {min_duration_sec:.1f}s of sustained phonation."
        )

    # 1. Edge trimming to reduce onset/offset transients
    to_time = duration - trim_end_sec
    from_time = trim_start_sec
    if to_time <= from_time + 0.2:
        # Fallback for borderline duration: trim less
        from_time = 0.05
        to_time = duration - 0.05

    sound_trimmed = sound.extract_part(from_time=from_time, to_time=to_time, preserve_times=False)

    # 2. Intensity Normalization
    try:
        sound_trimmed.scale_intensity(target_intensity_db)
    except Exception as e:
        logger.warning(f"Intensity scaling warning: {e}")

    # 3. Pitch Tracking
    pitch = sound_trimmed.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
    f0_values = pitch.selected_array["frequency"]
    voiced_f0 = f0_values[f0_values > 0]

    if len(voiced_f0) < 5:
        raise ValueError(
            "No voiced speech detected in this recording. "
            "Please record a steady sustained vowel (e.g., 'aaaah') at a clear volume."
        )

    # 4. Point Process for Jitter / Shimmer
    point_process = parselmouth.praat.call(
        sound_trimmed, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling
    )

    fo = float(np.mean(voiced_f0))
    fhi = float(np.max(voiced_f0))
    flo = float(np.min(voiced_f0))

    # Jitter measurements
    jitter_local = float(parselmouth.praat.call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
    jitter_abs = float(parselmouth.praat.call(point_process, "Get jitter (local, absolute)", 0, 0, 0.0001, 0.02, 1.3))
    rap = float(parselmouth.praat.call(point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3))
    ppq = float(parselmouth.praat.call(point_process, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3))
    ddp = float(rap * 3.0)

    # Shimmer measurements
    shimmer_local = float(parselmouth.praat.call([sound_trimmed, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    shimmer_db = float(parselmouth.praat.call([sound_trimmed, point_process], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    apq3 = float(parselmouth.praat.call([sound_trimmed, point_process], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    apq5 = float(parselmouth.praat.call([sound_trimmed, point_process], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    apq11 = float(parselmouth.praat.call([sound_trimmed, point_process], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    dda = float(apq3 * 3.0)

    # Harmonicity & Noise-to-Harmonics
    harmonicity = parselmouth.praat.call(sound_trimmed, "To Harmonicity (cc)", 0.01, pitch_floor, 0.1, 1.0)
    hnr = float(parselmouth.praat.call(harmonicity, "Get mean", 0, 0))
    # True acoustic relationship: NHR = 10^(-HNR/10)
    if hnr > 0:
        nhr = float(10.0 ** (-hnr / 10.0))
    else:
        nhr = 1.0

    features = np.array([
        fo, fhi, flo,
        jitter_local, jitter_abs, rap, ppq, ddp,
        shimmer_local, shimmer_db, apq3, apq5, apq11, dda,
        nhr, hnr
    ], dtype=np.float64)

    readable = {
        "Fundamental Frequency (Fo)": f"{fo:.1f} Hz (Range: {flo:.1f}–{fhi:.1f} Hz)",
        "Jitter (Local %)": f"{jitter_local * 100:.3f}%",
        "Shimmer (Local)": f"{shimmer_local:.4f}",
        "Harmonic-to-Noise Ratio (HNR)": f"{hnr:.1f} dB",
        "Noise-to-Harmonic Ratio (NHR)": f"{nhr:.4f}"
    }

    return features, readable


def extract_extended_audio_features(
    audio_input: Union[str, Path, parselmouth.Sound],
    trim_start_sec: float = 0.2,
    trim_end_sec: float = 0.2,
    target_intensity_db: float = 70.0,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
    min_duration_sec: float = 0.8,
) -> Tuple[np.ndarray, Dict[str, str]]:
    """Extract extended 43 acoustic vocal features (16 MDVP + CPPS + 13 MFCCs + 13 Delta MFCCs).

    Parameters
    ----------
    audio_input : Union[str, Path, parselmouth.Sound]
        Audio file path or existing parselmouth.Sound instance.
    trim_start_sec : float, default=0.2
        Seconds to trim from onset.
    trim_end_sec : float, default=0.2
        Seconds to trim from offset.
    target_intensity_db : float, default=70.0
        Intensity normalization target in dB SPL.
    pitch_floor : float, default=75.0
        Minimum pitch search boundary in Hz.
    pitch_ceiling : float, default=500.0
        Maximum pitch search boundary in Hz.
    min_duration_sec : float, default=0.8
        Minimum required audio duration.

    Returns
    -------
    Tuple[np.ndarray, Dict[str, str]]
        - 43-element numpy array:
            [0:16]  16 MDVP features
            [16]    CPPS (Cepstral Peak Prominence Smoothed)
            [17:30] 13 MFCCs (mean across frames)
            [30:43] 13 Delta MFCCs (mean frame-to-frame difference)
        - Human-readable summary dictionary.
    """
    # 1. Base 16 MDVP features
    base_features, readable = extract_parselmouth_features(
        audio_input=audio_input,
        trim_start_sec=trim_start_sec,
        trim_end_sec=trim_end_sec,
        target_intensity_db=target_intensity_db,
        pitch_floor=pitch_floor,
        pitch_ceiling=pitch_ceiling,
        min_duration_sec=min_duration_sec,
    )

    # 2. Get trimmed sound for cepstral / spectral analysis
    if isinstance(audio_input, parselmouth.Sound):
        sound = audio_input
    else:
        sound = parselmouth.Sound(str(audio_input))

    total_duration = sound.get_total_duration()
    start_time = max(0.0, trim_start_sec)
    end_time = max(start_time + 0.1, total_duration - trim_end_sec)
    sound_trimmed = sound.extract_part(from_time=start_time, to_time=end_time, preserve_times=True)

    # 3. CPPS (Cepstral Peak Prominence Smoothed) via Praat PowerCepstrogram
    try:
        pc = parselmouth.praat.call(sound_trimmed, "To PowerCepstrogram", 60.0, 0.002, 5000.0, 50.0)
        cpps = float(
            parselmouth.praat.call(
                pc,
                "Get CPPS",
                False,
                0.01,
                0.001,
                60.0,
                330.0,
                0.05,
                "Parabolic",
                0.001,
                0.05,
                "Straight",
                "Robust",
            )
        )
    except Exception as exc:
        logger.warning(f"CPPS calculation fallback: {exc}")
        cpps = 0.0

    # 4. 13 MFCCs and 13 Delta MFCCs via Praat MFCC
    try:
        mfcc_obj = parselmouth.praat.call(sound_trimmed, "To MFCC", 13, 0.025, 0.010, 100.0, 100.0, 0.0)
        matrix_obj = parselmouth.praat.call(mfcc_obj, "To Matrix")
        mfcc_arr = matrix_obj.as_array()  # Shape: (13, n_frames)
        mfcc_means = np.mean(mfcc_arr, axis=1)
        if mfcc_arr.shape[1] > 1:
            delta_mfccs = np.mean(np.diff(mfcc_arr, axis=1), axis=1)
        else:
            delta_mfccs = np.zeros(13, dtype=np.float64)
    except Exception as exc:
        logger.warning(f"MFCC calculation fallback: {exc}")
        mfcc_means = np.zeros(13, dtype=np.float64)
        delta_mfccs = np.zeros(13, dtype=np.float64)

    extended_features = np.concatenate([
        base_features,
        np.array([cpps], dtype=np.float64),
        mfcc_means,
        delta_mfccs,
    ])

    readable["Cepstral Peak Prominence (CPPS)"] = f"{cpps:.2f} dB"
    readable["MFCC_1 (Energy/Low-band)"] = f"{mfcc_means[0]:.2f}"

    return extended_features, readable
