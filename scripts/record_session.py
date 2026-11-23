#!/usr/bin/env python3
"""Physical Kiosk Session Recording & Inference Workflow (NeuroVox Edge).

Executes the standardized edge clinical protocol:
1. Ingest acoustic phonation via AudioSource (FileSource for testing, UsbMicSource for Pi kiosk).
2. Execute automated pre-inference acoustic quality screening (SNR, clipping, voicing, duration).
3. Extract standardized Praat/Parselmouth acoustic biomarkers.
4. Execute progression/screening model inference.
5. Record patient session telemetry to local SQLite edge store.

When USB microphone hardware is not yet physically attached, UsbMicSource gracefully
notifies the user that edge capture is PENDING HARDWARE (see docs/hardware_handoff.md).
"""
import argparse
import datetime
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Optional

import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_source import AudioSource, FileSource, UsbMicSource
from src.features.audio import extract_parselmouth_features
from src.features.quality import AudioQualityReport, QualityStatus, check_audio_quality
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger("record_session")


def init_kiosk_database(db_path: Path):
    """Initialize local SQLite edge storage for kiosk patient sessions."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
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
                predicted_updrs REAL,
                inference_latency_ms REAL,
                status_notes TEXT
            )
        """)
        conn.commit()


def run_kiosk_workflow(
    source: AudioSource,
    patient_id: int,
    db_path: Path,
    onnx_model_path: Path,
    features_json_path: Path,
) -> dict:
    """Execute end-to-end kiosk session workflow."""
    init_kiosk_database(db_path)
    t_start = time.perf_counter()
    timestamp_str = datetime.datetime.now(datetime.timezone.utc).isoformat()

    logger.info(f"Starting kiosk session for Patient #{patient_id} via {source.source_name}...")

    # 1. Ingestion
    sound = source.get_sound()

    # 2. Quality screening gate
    q_report: AudioQualityReport = check_audio_quality(sound)
    logger.info(f"Quality Screening Verdict: {q_report.summary()}")

    if not q_report.is_acceptable:
        logger.warning("Quality gate failed. Session rejected; logging rejection to SQLite.")
        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO kiosk_sessions (
                    timestamp, patient_id, source_name, quality_status,
                    duration_sec, estimated_snr_db, voiced_fraction, clipping_ratio,
                    predicted_updrs, inference_latency_ms, status_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                timestamp_str, patient_id, source.source_name, q_report.status.value,
                q_report.duration_sec, q_report.estimated_snr_db, q_report.voiced_fraction,
                q_report.clipping_ratio, None, None, "; ".join(q_report.rejection_reasons)
            ))
            conn.commit()
        return {
            "status": "REJECTED",
            "patient_id": patient_id,
            "quality": q_report.summary(),
            "predicted_updrs": None
        }

    # 3. Acoustic biomarker extraction
    feats, _ = extract_parselmouth_features(sound)

    # 4. Model inference
    with open(features_json_path, "r", encoding="utf-8") as f:
        feat_meta = json.load(f)
    n_features = len(feat_meta["features"])

    feat_vector = np.zeros((1, n_features), dtype=np.float32)
    n_copy = min(len(feats), n_features)
    feat_vector[0, :n_copy] = feats[:n_copy]

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    t_infer_start = time.perf_counter()
    pred = session.run([output_name], {input_name: feat_vector})[0]
    infer_latency_ms = (time.perf_counter() - t_infer_start) * 1000.0
    predicted_updrs = float(np.ravel(pred)[0])

    # 5. Local database write
    status_note = "; ".join(q_report.warnings) if q_report.warnings else "Optimal capture"
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO kiosk_sessions (
                timestamp, patient_id, source_name, quality_status,
                duration_sec, estimated_snr_db, voiced_fraction, clipping_ratio,
                predicted_updrs, inference_latency_ms, status_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp_str, patient_id, source.source_name, q_report.status.value,
            q_report.duration_sec, q_report.estimated_snr_db, q_report.voiced_fraction,
            q_report.clipping_ratio, predicted_updrs, infer_latency_ms, status_note
        ))
        conn.commit()

    total_latency_ms = (time.perf_counter() - t_start) * 1000.0
    logger.info(f"Session complete in {total_latency_ms:.1f}ms (Inference: {infer_latency_ms:.2f}ms). Predicted UPDRS: {predicted_updrs:.2f}")

    return {
        "status": "SUCCESS",
        "patient_id": patient_id,
        "quality_status": q_report.status.value,
        "predicted_updrs": round(predicted_updrs, 2),
        "inference_latency_ms": round(infer_latency_ms, 2),
        "total_latency_ms": round(total_latency_ms, 2)
    }


def main():
    parser = argparse.ArgumentParser(description="NeuroVox Edge Kiosk Session Workflow")
    parser.add_argument("--source", choices=["file", "usb"], default="file", help="Audio source to capture from")
    parser.add_argument("--wav-path", type=str, default="data/sample_audio.wav", help="Path to WAV file (for --source file)")
    parser.add_argument("--patient-id", type=int, default=1, help="Patient identifier integer")
    parser.add_argument("--db-path", type=str, default="data/kiosk_sessions.db", help="Path to local SQLite storage")
    args = parser.parse_args()

    config = load_config()
    artifacts_dir = PROJECT_ROOT / "artifacts"
    onnx_path = artifacts_dir / "progression_model.onnx"
    features_path = artifacts_dir / "progression_features.json"
    db_path = PROJECT_ROOT / args.db_path

    if args.source == "usb":
        logger.info("Attempting to connect to USB microphone...")
        try:
            hw_cfg = config.get("hardware", {}).get("audio", {})
            source = UsbMicSource(
                device_name=hw_cfg.get("device_name", "hw:1,0"),
                sample_rate=hw_cfg.get("sample_rate", 44100),
                gain_db=hw_cfg.get("gain_db", 0.0)
            )
        except NotImplementedError as e:
            logger.error(f"{e}")
            sys.exit(2)
    else:
        wav_file = Path(args.wav_path)
        if not wav_file.is_file():
            wav_file = PROJECT_ROOT / args.wav_path
        source = FileSource(wav_file)

    res = run_kiosk_workflow(source, args.patient_id, db_path, onnx_path, features_path)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
