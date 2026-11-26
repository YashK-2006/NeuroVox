"""Profile-only estimate of pitch period entropy from voiced Praat frames."""
import numpy as np
import parselmouth


def pitch_period_entropy(sound: parselmouth.Sound) -> float | None:
    """Entropy (bits) of whitened semitone pitch in 30 bins over ±1.5 semitones.

    Based on Little et al., doi:10.1109/TBME.2008.2005954. This local
    implementation uses an order-two least-squares predictor and only
    consecutive voiced frames. It is not calibrated against UCI PPE.
    """
    f0 = sound.to_pitch(pitch_floor=75, pitch_ceiling=500).selected_array["frequency"]
    if len(f0) < 5:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(f0, 3)
    voiced = windows[(windows > 0).all(axis=1)]
    if len(voiced) < 5:
        return None
    pitch = 12 * np.log2(voiced / 130.8128)
    design = np.column_stack((np.ones(len(pitch)), pitch[:, :2]))
    coefficients = np.linalg.lstsq(design, pitch[:, 2], rcond=None)[0]
    residual = pitch[:, 2] - design @ coefficients
    residual[np.abs(residual) < 1e-10] = 0  # ignore solver roundoff at bin edge
    counts, _ = np.histogram(residual, bins=30, range=(-1.5, 1.5))
    if not counts.sum():
        return None
    probabilities = counts[counts > 0] / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))
