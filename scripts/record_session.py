#!/usr/bin/env python3
"""Run one Track B voice screening session through the AudioSource interface.

WAV input works now. USB capture remains PENDING HARDWARE in UsbMicSource.
"""
import argparse
import datetime
import json
from pathlib import Path
import sqlite3
import sys
import time

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_source import AudioSource, FileSource, UsbMicSource
from src.pipeline import run_screening_pipeline
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger("record_session")


def init_kiosk_database(db_path: Path):
    """Create local session storage for screening outputs."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS kiosk_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                patient_id INTEGER NOT NULL,
                source_name TEXT NOT NULL,
                quality_status TEXT NOT NULL,
                duration_sec REAL,
                estimated_snr_db REAL,
                voiced_fraction REAL,
                clipping_ratio REAL,
                pd_probability REAL,
                screening_prediction INTEGER,
                threshold REAL,
                total_latency_ms REAL,
                status_notes TEXT
            )
        """)


def run_kiosk_workflow(
    source: AudioSource,
    patient_id: int,
    db_path: Path,
    screening_model,
    threshold: float,
) -> dict:
    """Run the audio-only screening pipeline and persist its result."""
    init_kiosk_database(db_path)
    started = time.perf_counter()
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    output = run_screening_pipeline(source, screening_model, threshold)
    quality = output["quality"]
    total_latency_ms = (time.perf_counter() - started) * 1000.0
    notes = "; ".join(quality.rejection_reasons or quality.warnings)
    if not notes:
        notes = "No quality warnings"

    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            INSERT INTO kiosk_sessions (
                timestamp, patient_id, source_name, quality_status, duration_sec,
                estimated_snr_db, voiced_fraction, clipping_ratio, pd_probability,
                screening_prediction, threshold, total_latency_ms, status_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp, patient_id, output["source_name"], quality.status.value,
            quality.duration_sec, quality.estimated_snr_db, quality.voiced_fraction,
            quality.clipping_ratio, output["pd_probability"], output["prediction"],
            threshold, total_latency_ms, notes,
        ))

    output.pop("features", None)
    output.pop("readable_features", None)
    output["patient_id"] = patient_id
    output["quality_status"] = quality.status.value
    output["total_latency_ms"] = round(total_latency_ms, 2)
    return output


def main():
    parser = argparse.ArgumentParser(description="NeuroVox audio screening session")
    parser.add_argument("--source", choices=["file", "usb"], default="file")
    parser.add_argument("--wav-path", default="data/sample_audio.wav")
    parser.add_argument("--patient-id", type=int, default=1)
    parser.add_argument("--db-path", default="data/kiosk_sessions.db")
    args = parser.parse_args()

    config = load_config()
    if args.source == "usb":
        hw = config.get("hardware", {}).get("audio", {})
        source = UsbMicSource(
            device_name=hw.get("device_name", "default"),
            sample_rate=hw.get("sample_rate", 44100),
            gain_db=hw.get("gain_db", 0.0),
            channels=hw.get("channels", 1),
            calibration_factor=hw.get("calibration_factor", 1.0),
        )
    else:
        wav_path = Path(args.wav_path)
        source = FileSource(wav_path if wav_path.is_file() else PROJECT_ROOT / wav_path)

    metrics = json.loads((PROJECT_ROOT / "artifacts/metrics.json").read_text())
    threshold = metrics["track_b_screening"]["mean_nested_threshold"]
    model = joblib.load(PROJECT_ROOT / "artifacts/screening_model.joblib")
    result = run_kiosk_workflow(source, args.patient_id, PROJECT_ROOT / args.db_path, model, threshold)
    print(json.dumps({k: v for k, v in result.items() if k != "quality"}, indent=2))


if __name__ == "__main__":
    main()
