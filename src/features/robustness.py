"""Microphone and acoustic channel robustness simulation engine.

Simulates acoustic distortions commonly encountered across recording hardware:
- Band-limiting (e.g., standard telephone bandpass 300–3,400 Hz).
- Downsampling / Resampling (8 kHz, 16 kHz, 44.1 kHz).
- Gain variations (-6 dB attenuation, +6 dB amplification).
- Additive background noise at controlled SNR (e.g., 20 dB, 15 dB).

Measures and reports biomarker sensitivity and downstream model output shifts.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import parselmouth
from scipy import signal as sp_signal
import soundfile as sf

from src.features.audio import FEATURE_NAMES, extract_parselmouth_features
from src.utils.logging import get_logger

logger = get_logger("features.robustness")


@dataclass
class DistortionResult:
    """Results of applying a specific acoustic distortion to an audio sample."""

    condition_name: str
    original_features: Dict[str, float]
    distorted_features: Dict[str, float]
    feature_relative_changes_pct: Dict[str, float]
    model_output_original: Optional[float] = None
    model_output_distorted: Optional[float] = None
    model_output_shift: Optional[float] = None


def apply_bandlimiting(
    samples: np.ndarray,
    sr: int,
    low_cutoff: float = 300.0,
    high_cutoff: float = 3400.0,
    order: int = 4,
) -> np.ndarray:
    """Apply Butterworth bandpass filter simulating telephone/remote transmission."""
    nyquist = 0.5 * sr
    low = max(0.01, min(low_cutoff / nyquist, 0.99))
    high = max(low + 0.01, min(high_cutoff / nyquist, 0.99))
    b, a = sp_signal.butter(order, [low, high], btype="bandpass")
    return sp_signal.filtfilt(b, a, samples).astype(np.float32)


def apply_resampling(samples: np.ndarray, orig_sr: int, target_sr: int) -> Tuple[np.ndarray, int]:
    """Resample audio to target sampling frequency."""
    if orig_sr == target_sr:
        return samples.copy(), orig_sr
    num_target_samples = int(round(len(samples) * float(target_sr) / orig_sr))
    resampled = sp_signal.resample(samples, num_target_samples).astype(np.float32)
    return resampled, target_sr


def apply_gain(samples: np.ndarray, gain_db: float) -> np.ndarray:
    """Apply linear gain scaling corresponding to gain_db."""
    factor = 10.0 ** (gain_db / 20.0)
    scaled = samples * factor
    # Prevent digital clipping at hard float ceiling
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


def apply_additive_noise(samples: np.ndarray, target_snr_db: float = 20.0, random_seed: int = 42) -> np.ndarray:
    """Add Gaussian noise scaled to achieve the target Signal-to-Noise Ratio (SNR)."""
    signal_power = np.mean(samples**2)
    if signal_power <= 1e-12:
        return samples.copy()
    noise_power = signal_power / (10.0 ** (target_snr_db / 10.0))
    rng = np.random.default_rng(random_seed)
    noise = rng.normal(0.0, np.sqrt(noise_power), size=len(samples)).astype(np.float32)
    return np.clip(samples + noise, -1.0, 1.0).astype(np.float32)


def run_microphone_robustness_benchmark(
    audio_path: Union[str, Path],
    model: Optional[Any] = None,
    output_type: str = "classification_probability",
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Execute complete suite of acoustic distortion tests on an audio recording.

    Distortions evaluated:
    1. Bandlimiting (300–3400 Hz telephone bandpass)
    2. Resampling (Downsampling to 16 kHz)
    3. Resampling (Downsampling to 8 kHz telephone audio)
    4. Gain change (+6 dB amplification)
    5. Gain change (-6 dB attenuation)
    6. Additive background noise (SNR = 20 dB)
    7. Additive background noise (SNR = 12 dB)

    Parameters
    ----------
    audio_path : Union[str, Path]
        Path to clean input .wav file.
    model : Optional[Any]
        Trained model (e.g. screening classifier or regression model).
    output_type : str
        'classification_probability' or 'regression_value'.

    Returns
    -------
    Dict[str, Any]
        Dictionary of distortion condition results and summary statistics.
    """
    path = Path(audio_path)
    orig_snd = parselmouth.Sound(str(path))
    orig_sr = int(orig_snd.sampling_frequency)
    orig_samples = orig_snd.values[0].astype(np.float32)

    # Extract baseline clean features
    clean_vec, _ = extract_parselmouth_features(orig_snd)
    clean_dict = dict(zip(FEATURE_NAMES, clean_vec.tolist()))

    clean_model_pred = None
    if model is not None:
        try:
            if output_type == "classification_probability":
                clean_model_pred = float(model.predict_proba([clean_vec])[0][1])
            else:
                clean_model_pred = float(model.predict([clean_vec])[0])
        except Exception as exc:
            logger.warning(f"Baseline model prediction failed: {exc}")

    conditions: Dict[str, parselmouth.Sound] = {}

    # 1. Bandpass 300-3400 Hz
    bp_samples = apply_bandlimiting(orig_samples, orig_sr, low_cutoff=300.0, high_cutoff=3400.0)
    conditions["Bandlimiting (300–3400 Hz)"] = parselmouth.Sound(bp_samples, sampling_frequency=orig_sr)

    # 2. Resampling to 16 kHz
    r16_samples, r16_sr = apply_resampling(orig_samples, orig_sr, target_sr=16000)
    conditions["Resampling (16 kHz)"] = parselmouth.Sound(r16_samples, sampling_frequency=r16_sr)

    # 3. Resampling to 8 kHz
    r8_samples, r8_sr = apply_resampling(orig_samples, orig_sr, target_sr=8000)
    conditions["Resampling (8 kHz)"] = parselmouth.Sound(r8_samples, sampling_frequency=r8_sr)

    # 4. Gain +6 dB
    gain_pos_samples = apply_gain(orig_samples, gain_db=6.0)
    conditions["Gain (+6 dB)"] = parselmouth.Sound(gain_pos_samples, sampling_frequency=orig_sr)

    # 5. Gain -6 dB
    gain_neg_samples = apply_gain(orig_samples, gain_db=-6.0)
    conditions["Gain (-6 dB)"] = parselmouth.Sound(gain_neg_samples, sampling_frequency=orig_sr)

    # 6. Additive noise 20 dB SNR
    noise_20_samples = apply_additive_noise(orig_samples, target_snr_db=20.0, random_seed=random_seed)
    conditions["Additive Noise (SNR 20 dB)"] = parselmouth.Sound(noise_20_samples, sampling_frequency=orig_sr)

    # 7. Additive noise 12 dB SNR
    noise_12_samples = apply_additive_noise(orig_samples, target_snr_db=12.0, random_seed=random_seed)
    conditions["Additive Noise (SNR 12 dB)"] = parselmouth.Sound(noise_12_samples, sampling_frequency=orig_sr)

    results: Dict[str, Any] = {}

    for cond_name, dist_snd in conditions.items():
        try:
            dist_vec, _ = extract_parselmouth_features(dist_snd)
            dist_dict = dict(zip(FEATURE_NAMES, dist_vec.tolist()))

            rel_changes = {}
            for k in FEATURE_NAMES:
                base_v = clean_dict[k]
                dist_v = dist_dict[k]
                if abs(base_v) > 1e-9:
                    rel_changes[k] = round(float((dist_v - base_v) / abs(base_v) * 100.0), 2)
                else:
                    rel_changes[k] = 0.0

            dist_model_pred = None
            pred_shift = None
            if model is not None:
                try:
                    if output_type == "classification_probability":
                        dist_model_pred = float(model.predict_proba([dist_vec])[0][1])
                    else:
                        dist_model_pred = float(model.predict([dist_vec])[0])
                    if clean_model_pred is not None:
                        pred_shift = round(float(dist_model_pred - clean_model_pred), 4)
                except Exception as exc:
                    logger.warning(f"Distorted prediction failed for {cond_name}: {exc}")

            results[cond_name] = {
                "features": {k: round(v, 5) for k, v in dist_dict.items()},
                "relative_changes_percent": rel_changes,
                "model_output": round(dist_model_pred, 4) if dist_model_pred is not None else None,
                "model_output_shift": pred_shift,
            }
        except Exception as exc:
            logger.warning(f"Condition {cond_name} feature extraction failed: {exc}")
            results[cond_name] = {"error": str(exc)}

    return {
        "baseline_features": {k: round(v, 5) for k, v in clean_dict.items()},
        "baseline_model_output": round(clean_model_pred, 4) if clean_model_pred is not None else None,
        "conditions": results,
    }
