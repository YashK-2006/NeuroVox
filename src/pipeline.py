"""Audio-source-independent voice screening pipeline."""
from typing import Any, Dict

import numpy as np
import parselmouth

from src.audio_source import AudioSource
from src.features.audio import extract_parselmouth_features
from src.features.quality import AudioQualityReport, check_audio_quality
from src.utils.config import load_config


def run_screening_pipeline(
    source: AudioSource,
    model: Any,
    threshold: float,
    config: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run quality gate, acoustic extraction, and Track B screening via AudioSource."""
    result = screen_sound(source.get_sound(), model, threshold, config)
    result["source_name"] = source.source_name
    return result


def screen_sound(sound: parselmouth.Sound, model: Any, threshold: float, config=None) -> Dict[str, Any]:
    """Screen an acquired waveform so the caller can also archive that exact capture."""
    config = config or load_config()
    quality: AudioQualityReport = check_audio_quality(sound, config=config)
    result: Dict[str, Any] = {
        "quality": quality,
        "features": None,
        "pd_probability": None,
        "prediction": None,
        "threshold": float(threshold),
    }
    if not quality.is_acceptable:
        result["status"] = "REJECTED"
        return result

    features, readable = extract_parselmouth_features(sound)
    vector = np.asarray(features, dtype=np.float64).reshape(1, -1)
    probability = float(model.predict_proba(vector)[0, 1])
    result.update({
        "status": "SUCCESS",
        "features": features,
        "readable_features": readable,
        "pd_probability": probability,
        "prediction": int(probability >= threshold),
    })
    return result
