"""Phase E: ONNX Export and Edge Inference Latency & Memory Benchmark.

Converts the best progression tree model (LightGBM) to ONNX format,
benchmarks single-sample inference latency and memory footprint on this host,
verifies numerical equivalence against native LightGBM, and records metrics.
"""
import json
from pathlib import Path
import resource
import time
from typing import Dict, Tuple
import joblib
import numpy as np
import pandas as pd

from src.utils.logging import get_logger
from src.utils.run_log import log_pipeline_run

logger = get_logger("benchmark_onnx")


def export_lightgbm_to_onnx(
    model_path: Path,
    features_path: Path,
    onnx_out_path: Path,
    target_opset: int = 15,
) -> Path:
    """Convert LightGBM progression model to ONNX format."""
    import onnxmltools
    from skl2onnx.common.data_types import FloatTensorType

    logger.info(f"Loading trained progression model from {model_path}...")
    saved_obj = joblib.load(model_path)

    # Progression model is QuantileProgressionEnsemble
    if hasattr(saved_obj, "point_model"):
        lgb_estimator = saved_obj.point_model
    elif hasattr(saved_obj, "model"):
        lgb_estimator = saved_obj.model
    else:
        lgb_estimator = saved_obj

    with open(features_path, "r", encoding="utf-8") as f:
        feat_meta = json.load(f)
    n_features = len(feat_meta["features"])

    logger.info(f"Converting LightGBM regressor ({n_features} input features) to ONNX (opset {target_opset})...")
    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = onnxmltools.convert_lightgbm(
        lgb_estimator,
        initial_types=initial_type,
        target_opset=target_opset,
    )

    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(onnx_out_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    logger.info(f"Saved ONNX model artifact to {onnx_out_path} ({onnx_out_path.stat().st_size / 1024:.1f} KB)")
    return onnx_out_path


def benchmark_onnx_inference(
    onnx_model_path: Path,
    features_path: Path,
    n_iterations: int = 1000,
    warmup_iterations: int = 50,
) -> Dict[str, float]:
    """Benchmark ONNX Runtime single-sample latency and memory consumption."""
    import onnxruntime as ort

    logger.info(f"Initializing ONNX Runtime InferenceSession for {onnx_model_path}...")
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(onnx_model_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    with open(features_path, "r", encoding="utf-8") as f:
        feat_meta = json.load(f)
    n_features = len(feat_meta["features"])

    # Synthetic sample vector
    rng = np.random.default_rng(42)
    sample_input = rng.normal(0, 1, size=(1, n_features)).astype(np.float32)

    # Warmup
    for _ in range(warmup_iterations):
        _ = session.run([output_name], {input_name: sample_input})

    # Timed single-sample iterations
    latencies_ms = []
    t_start_total = time.perf_counter()
    for _ in range(n_iterations):
        t0 = time.perf_counter()
        _ = session.run([output_name], {input_name: sample_input})
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
    total_time = time.perf_counter() - t_start_total

    # Memory consumption (macOS ru_maxrss is in bytes; Linux in kB)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    import platform
    if platform.system() == "Darwin":
        max_rss_mb = ru.ru_maxrss / (1024.0 * 1024.0)
    else:
        max_rss_mb = ru.ru_maxrss / 1024.0

    mean_lat = float(np.mean(latencies_ms))
    median_lat = float(np.median(latencies_ms))
    p95_lat = float(np.percentile(latencies_ms, 95))
    p99_lat = float(np.percentile(latencies_ms, 99))
    throughput = float(n_iterations / total_time)

    metrics = {
        "n_iterations": n_iterations,
        "mean_latency_ms": round(mean_lat, 4),
        "median_latency_ms": round(median_lat, 4),
        "p95_latency_ms": round(p95_lat, 4),
        "p99_latency_ms": round(p99_lat, 4),
        "throughput_samples_per_sec": round(throughput, 1),
        "peak_rss_mb": round(max_rss_mb, 2),
        "model_file_size_kb": round(onnx_model_path.stat().st_size / 1024.0, 2),
        "host_platform": platform.platform(),
        "host_processor": platform.processor() or "Apple Silicon",
    }

    logger.info("ONNX Edge Benchmark Results (Host Machine):")
    logger.info(f"  Mean Latency:        {mean_lat:.3f} ms / sample")
    logger.info(f"  Median Latency:      {median_lat:.3f} ms / sample")
    logger.info(f"  95th Percentile:     {p95_lat:.3f} ms / sample")
    logger.info(f"  Throughput:          {throughput:,.0f} samples/sec")
    logger.info(f"  Peak RSS Memory:     {max_rss_mb:.1f} MB")
    return metrics


def verify_numerical_equivalence(
    model_path: Path,
    onnx_model_path: Path,
    features_path: Path,
    n_samples: int = 100,
) -> float:
    """Verify max absolute deviation between native LightGBM and ONNX Runtime predictions."""
    import onnxruntime as ort

    saved_obj = joblib.load(model_path)
    lgb_estimator = saved_obj.point_model if hasattr(saved_obj, "point_model") else saved_obj

    with open(features_path, "r", encoding="utf-8") as f:
        feat_meta = json.load(f)
    n_features = len(feat_meta["features"])

    session = ort.InferenceSession(str(onnx_model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    rng = np.random.default_rng(123)
    test_batch = rng.normal(0, 1, size=(n_samples, n_features)).astype(np.float32)

    native_preds = lgb_estimator.predict(test_batch)
    onnx_preds = session.run([output_name], {input_name: test_batch})[0].flatten()

    max_diff = float(np.max(np.abs(native_preds - onnx_preds)))
    logger.info(f"Numerical verification (N={n_samples}): Max Absolute Deviation = {max_diff:.6e}")
    return max_diff


def main():
    logger.info("Starting Phase E: ONNX Export and Benchmark Pipeline...")
    model_path = Path("artifacts/progression_model.joblib")
    features_path = Path("artifacts/progression_features.json")
    onnx_out_path = Path("artifacts/progression_model.onnx")
    out_json_path = Path("artifacts/onnx_benchmark.json")

    t0 = time.perf_counter()
    export_lightgbm_to_onnx(model_path, features_path, onnx_out_path)
    max_dev = verify_numerical_equivalence(model_path, onnx_out_path, features_path)
    benchmark_res = benchmark_onnx_inference(onnx_out_path, features_path, n_iterations=1000)
    benchmark_res["max_absolute_numerical_deviation"] = round(max_dev, 8)
    duration = time.perf_counter() - t0

    # Save to artifacts/onnx_benchmark.json
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_res, f, indent=2)

    # Update artifacts/metrics.json
    metrics_path = Path("artifacts/metrics.json")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    metrics["onnx_runtime_benchmark"] = benchmark_res
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Record in run log
    log_pipeline_run(
        pipeline_name="onnx_export_and_benchmark",
        metrics=benchmark_res,
        duration_seconds=duration,
        notes="Phase E ONNX export and edge latency/memory benchmarking.",
    )

    logger.info(f"Phase E ONNX benchmark completed in {duration:.2f}s.")


if __name__ == "__main__":
    main()
