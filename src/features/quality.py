"""Audio quality validation and integrity screening for voice biomarkers.

Provides standardized pre-inference validation:
- Sampling rate compliance (warn if below 22.05 kHz).
- Peak saturation and digital clipping detection.
- Estimated Signal-to-Noise Ratio (SNR) in dB.
- Phonation duration compliance (optimal: 3.0–5.0 seconds).
- Voiced frame fraction verification (detects unvoiced or silent audio).
- Quality status: PASS, WARN, or REJECT with actionable diagnostic messages.
"""
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import parselmouth
from parselmouth.praat import call

from src.utils.logging import get_logger

logger = get_logger("features.quality")


class QualityStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    REJECT = "REJECT"


@dataclass
class AudioQualityReport:
    """Encapsulates acoustic quality metrics, compliance flags, and verdict."""

    status: QualityStatus
    is_acceptable: bool  # True if PASS or WARN, False if REJECT
    sampling_rate: int
    duration_sec: float
    clipping_ratio: float
    clipped_sample_count: int
    estimated_snr_db: float
    voiced_fraction: float
    warnings: List[str] = field(default_factory=list)
    rejection_reasons: List[str] = field(default_factory=list)

    def summary(self) -> str:
        """Provide a concise diagnostic text summary."""
        if self.status == QualityStatus.PASS:
            return f"✅ Quality PASS: {self.duration_sec:.1f}s, {self.sampling_rate} Hz, SNR {self.estimated_snr_db:.1f} dB"
        elif self.status == QualityStatus.WARN:
            reasons = "; ".join(self.warnings)
            return f"⚠️ Quality WARN: {reasons}"
        else:
            reasons = "; ".join(self.rejection_reasons)
            return f"❌ Quality REJECT: {reasons}"


def check_audio_quality(
    audio_input: Union[str, Path, parselmouth.Sound],
    min_duration_sec: float = 0.8,
    optimal_min_dur: float = 3.0,
    optimal_max_dur: float = 5.0,
    max_duration_sec: float = 15.0,
    min_sr_warning: int = 22050,
    clipping_warn_threshold: float = 0.001,  # 0.1% of samples
    clipping_reject_threshold: float = 0.02,  # 2.0% of samples
    snr_warn_threshold_db: float = 15.0,
    snr_reject_threshold_db: float = 6.0,
    min_voiced_fraction_warn: float = 0.45,
    min_voiced_fraction_reject: float = 0.20,
) -> AudioQualityReport:
    """Analyze audio waveform quality and return a comprehensive validation report.

    Parameters
    ----------
    audio_input : Union[str, Path, parselmouth.Sound]
        Audio path or parselmouth.Sound instance.

    Returns
    -------
    AudioQualityReport
        Validation verdict and detailed acoustic metrics.
    """
    if isinstance(audio_input, parselmouth.Sound):
        sound = audio_input
    else:
        sound = parselmouth.Sound(str(audio_input))

    sampling_rate = int(sound.sampling_frequency)
    duration_sec = float(sound.get_total_duration())
    samples = sound.values[0]
    total_samples = len(samples)

    warnings: List[str] = []
    rejection_reasons: List[str] = []

    # 1. Duration check
    if duration_sec < min_duration_sec:
        rejection_reasons.append(
            f"Duration ({duration_sec:.2f}s) is too short (minimum required: {min_duration_sec:.1f}s)"
        )
    elif duration_sec > max_duration_sec:
        rejection_reasons.append(
            f"Duration ({duration_sec:.1f}s) exceeds maximum allowable limit ({max_duration_sec:.1f}s)"
        )
    elif duration_sec < optimal_min_dur:
        warnings.append(
            f"Duration ({duration_sec:.1f}s) is below optimal 3.0–5.0s sustained phonation range"
        )
    elif duration_sec > optimal_max_dur:
        warnings.append(
            f"Duration ({duration_sec:.1f}s) is above optimal 3.0–5.0s range (vocal fatigue may elevate perturbation)"
        )

    # 2. Sampling rate check
    if sampling_rate < 16000:
        rejection_reasons.append(
            f"Sampling rate ({sampling_rate} Hz) is insufficient for high-frequency perturbation analysis"
        )
    elif sampling_rate < min_sr_warning:
        warnings.append(
            f"Sampling rate ({sampling_rate} Hz) is below standard 22.05 kHz; high harmonics may be attenuated"
        )

    # 3. Digital clipping check
    # Max peak amplitude in normalised float scale [-1.0, 1.0]
    max_amp = np.max(np.abs(samples)) if total_samples > 0 else 0.0
    if max_amp > 0:
        clipped_mask = np.abs(samples) >= 0.999
        clipped_count = int(np.sum(clipped_mask))
        clipping_ratio = float(clipped_count / total_samples) if total_samples > 0 else 0.0
    else:
        clipped_count = 0
        clipping_ratio = 0.0

    if clipping_ratio >= clipping_reject_threshold:
        rejection_reasons.append(
            f"Severe digital clipping detected ({clipping_ratio*100:.1f}% of samples saturated; max peak: {max_amp:.3f})"
        )
    elif clipping_ratio >= clipping_warn_threshold:
        warnings.append(
            f"Minor audio clipping detected ({clipping_ratio*100:.2f}% of samples saturated)"
        )

    # 4. Estimated Acoustic Signal-to-Noise Ratio (SNR / Harmonicity in dB)
    overall_rms = float(np.sqrt(np.mean(samples**2))) if total_samples > 0 else 0.0
    if overall_rms < 1e-4:
        rejection_reasons.append("Digital silence detected (RMS amplitude near zero)")
        estimated_snr_db = 0.0
    else:
        try:
            harmonicity = sound.to_harmonicity(time_step=0.01, minimum_pitch=75.0)
            valid_hnr = harmonicity.values[harmonicity.values != -200.0]
            if len(valid_hnr) > 0:
                estimated_snr_db = float(np.mean(valid_hnr))
            else:
                estimated_snr_db = 0.0
        except Exception:
            estimated_snr_db = 0.0

        if estimated_snr_db < snr_reject_threshold_db:
            rejection_reasons.append(
                f"Estimated acoustic SNR ({estimated_snr_db:.1f} dB) is too low (excessive background noise or poor harmonicity)"
            )
        elif estimated_snr_db < snr_warn_threshold_db:
            warnings.append(
                f"Estimated acoustic SNR ({estimated_snr_db:.1f} dB) is noisy; background noise may elevate jitter and shimmer"
            )

    # 5. Voiced frame fraction check via Parselmouth pitch
    try:
        pitch = sound.to_pitch(pitch_floor=75.0, pitch_ceiling=500.0)
        f0_arr = pitch.selected_array["frequency"]
        total_pitch_frames = len(f0_arr)
        if total_pitch_frames > 0:
            voiced_frames = np.sum(f0_arr > 0)
            voiced_fraction = float(voiced_frames / total_pitch_frames)
        else:
            voiced_fraction = 0.0
    except Exception:
        voiced_fraction = 0.0

    if voiced_fraction < min_voiced_fraction_reject:
        rejection_reasons.append(
            f"Insufficient voiced phonation ({voiced_fraction*100:.1f}% voiced); sustained vowel /a/ was not detected"
        )
    elif voiced_fraction < min_voiced_fraction_warn:
        warnings.append(
            f"Intermittent voicing ({voiced_fraction*100:.1f}% voiced); sustained phonation was unsteady"
        )

    # Final status determination
    if len(rejection_reasons) > 0:
        status = QualityStatus.REJECT
        is_acceptable = False
    elif len(warnings) > 0:
        status = QualityStatus.WARN
        is_acceptable = True
    else:
        status = QualityStatus.PASS
        is_acceptable = True

    return AudioQualityReport(
        status=status,
        is_acceptable=is_acceptable,
        sampling_rate=sampling_rate,
        duration_sec=round(duration_sec, 2),
        clipping_ratio=round(clipping_ratio, 4),
        clipped_sample_count=clipped_count,
        estimated_snr_db=round(estimated_snr_db, 1),
        voiced_fraction=round(voiced_fraction, 3),
        warnings=warnings,
        rejection_reasons=rejection_reasons,
    )
