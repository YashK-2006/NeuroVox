#!/usr/bin/env python3
"""Measure ONNX inference, the WAV screening pipeline, and process RSS.

Host results are measurements for this platform only. Raspberry Pi and USB
microphone measurements remain PENDING HARDWARE.
"""
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from typing import Any, Dict

import joblib
import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_source import FileSource
from src.pipeline import run_screening_pipeline
from src.utils.logging import get_logger

logger = get_logger("benchmark_edge")


def peak_rss_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(value / (1024 * 1024 if sys.platform == "darwin" else 1024), 2)


def open_onnx(onnx_path: Path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])


def benchmark_onnx_single_sample(onnx_path: Path, n_features: int, n_iterations: int = 10000, warmup: int = 100):
    session = open_onnx(onnx_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    sample = np.random.default_rng(42).normal(size=(1, n_features)).astype(np.float32)
    for _ in range(warmup):
        session.run([output_name], {input_name: sample})
    latencies = []
    for _ in range(n_iterations):
        started = time.perf_counter_ns()
        session.run([output_name], {input_name: sample})
        latencies.append((time.perf_counter_ns() - started) / 1e6)
    a = np.asarray(latencies)
    return {
        "n_iterations": n_iterations,
        "warmup_iterations": warmup,
        "mean_latency_ms": round(float(np.mean(a)), 4),
        "p50_latency_ms": round(float(np.percentile(a, 50)), 4),
        "p95_latency_ms": round(float(np.percentile(a, 95)), 4),
        "p99_latency_ms": round(float(np.percentile(a, 99)), 4),
    }


def measure_model_only_peak_rss(onnx_path: Path, n_features: int) -> float:
    """Measure peak RSS in a clean process containing only ONNX Runtime/model."""
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--model-rss-worker", str(onnx_path), str(n_features)],
        check=True, capture_output=True, text=True,
    )
    return float(json.loads(completed.stdout.strip().splitlines()[-1])["peak_rss_mb"])


def benchmark_full_pipeline(wav_path: Path, model, threshold: float, n_iterations: int = 100, warmup: int = 5):
    source = FileSource(wav_path)
    for _ in range(warmup):
        run_screening_pipeline(source, model, threshold)
    latencies = []
    for _ in range(n_iterations):
        started = time.perf_counter_ns()
        output = run_screening_pipeline(source, model, threshold)
        latencies.append((time.perf_counter_ns() - started) / 1e6)
        if output["status"] != "SUCCESS":
            raise ValueError(f"WAV pipeline rejected benchmark input: {output['quality'].summary()}")
    a = np.asarray(latencies)
    return {
        "pipeline": "FileSource -> config-driven quality gate -> 16-feature extraction -> Track B screening model",
        "n_iterations": n_iterations,
        "warmup_iterations": warmup,
        "mean_latency_ms": round(float(np.mean(a)), 2),
        "p50_latency_ms": round(float(np.percentile(a, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(a, 95)), 2),
        "p99_latency_ms": round(float(np.percentile(a, 99)), 2),
    }


def measure_app_process_tree_peak_rss(timeout_seconds: float = 15.0) -> float:
    """Launch Streamlit and sample aggregate RSS of its process tree."""
    env = dict(__import__("os").environ)
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    command = [
        sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "app/streamlit_app.py"),
        "--server.headless", "true", "--server.port", "18501",
        "--browser.gatherUsageStats", "false",
    ]
    proc = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    max_total = 0
    deadline = time.monotonic() + timeout_seconds
    try:
        while time.monotonic() < deadline and proc.poll() is None:
            listing = subprocess.run(
                ["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True, check=True,
            )
            parent_by_pid = {}
            rss_by_pid = {}
            for line in listing.stdout.splitlines():
                fields = line.split()
                if len(fields) == 3:
                    pid, ppid, rss_kb = map(int, fields)
                    parent_by_pid[pid] = ppid
                    rss_by_pid[pid] = rss_kb
            descendants = {proc.pid}
            changed = True
            while changed:
                new = {pid for pid, ppid in parent_by_pid.items() if ppid in descendants}
                changed = not new.issubset(descendants)
                descendants.update(new)
            max_total = max(max_total, sum(rss_by_pid.get(pid, 0) for pid in descendants))
            time.sleep(0.05)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    if max_total == 0:
        raise RuntimeError("Could not sample Streamlit process RSS")
    return round(max_total / 1024, 2)


def model_rss_worker(onnx_path: Path, n_features: int):
    session = open_onnx(onnx_path)
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0].name
    sample = np.zeros((1, n_features), dtype=np.float32)
    for _ in range(1000):
        session.run([out], {inp.name: sample})
    print(json.dumps({"peak_rss_mb": peak_rss_mb()}))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--model-rss-worker":
        model_rss_worker(Path(sys.argv[2]), int(sys.argv[3]))
        return

    artifacts = PROJECT_ROOT / "artifacts"
    onnx_path = artifacts / "progression_model.onnx"
    metadata = json.loads((artifacts / "progression_features.json").read_text())
    n_features = len(metadata["features"])
    metrics = json.loads((artifacts / "metrics.json").read_text())
    threshold = float(metrics["track_b_screening"]["mean_nested_threshold"])
    screening_model = joblib.load(artifacts / "screening_model.joblib")
    platform_name = platform.platform()

    payload: Dict[str, Any] = {
        "hardware_status": f"MEASURED on {platform_name}, NOT on Raspberry Pi 4. Raspberry Pi 4 and USB microphone are PENDING HARDWARE.",
        "measured_platform": {
            "os_platform": platform_name,
            "processor": platform.processor() or platform.machine(),
            "architecture": platform.machine(),
            "python_version": platform.python_version(),
        },
        "onnx_single_sample_inference": benchmark_onnx_single_sample(onnx_path, n_features, 10000, 100),
        "wav_screening_pipeline": benchmark_full_pipeline(
            PROJECT_ROOT / "data/sample_audio.wav", screening_model, threshold,
        ),
        "memory_profile": {
            "onnx_model_file_size_kb": round(onnx_path.stat().st_size / 1024, 2),
            "onnx_model_only_peak_rss_mb": measure_model_only_peak_rss(onnx_path, n_features),
            "streamlit_app_process_tree_peak_rss_mb": measure_app_process_tree_peak_rss(),
            "measurement_note": "Both RSS values are measured on the platform above; app RSS is the sampled aggregate for the Streamlit process tree.",
        },
        "target_edge_platform": {
            "hardware": "Raspberry Pi 4 Model B (4GB) [PENDING HARDWARE]",
            "operating_system": "Raspberry Pi OS (64-bit) [PENDING HARDWARE]",
            "microphone": "USB microphone selection and calibration [PENDING HARDWARE]",
        },
    }
    (artifacts / "edge_benchmark.json").write_text(json.dumps(payload, indent=2) + "\n")
    metrics["edge_hardware_benchmark"] = payload
    (artifacts / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
