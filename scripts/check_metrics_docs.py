#!/usr/bin/env python3
"""Fail if headline README metrics are inconsistent with artifacts/metrics.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
metrics = json.loads((ROOT / "artifacts/metrics.json").read_text())
readme = (ROOT / "README.md").read_text()


def require(label: str, text: str):
    if text not in readme:
        raise SystemExit(f"README metric mismatch ({label}): expected to find {text!r} from artifacts/metrics.json")


h28 = metrics["progression_sensitivity_analysis"]["forecast_horizons"]["H_28d"]
for key in ("mae_zero_change", "mae_per_subject_trend", "mae_time_only", "mae_voice_and_time"):
    require(f"H=28 {key}", f"{h28[key]:.3f}")

track_b = metrics["track_b_screening"]
require("Track B AUROC", f"{track_b['metrics_at_nested_threshold']['auroc']:.4f}")
require("Track B PR-AUC", f"{track_b['metrics_at_nested_threshold']['pr_auc']:.4f}")
require("Track B nested threshold", f"{track_b['mean_nested_threshold']:.3f}")
require("Track B subject prevalence", f"{track_b['dataset_demographics']['pd_prevalence_by_subjects'] * 100:.2f}%")
require("Track B AUROC chance", f"{track_b['dataset_demographics']['auroc_chance_baseline']:.2f}")

domain = metrics["track_b_screening"]["domain_shift"]["cross_dataset_transfer_and_harmonisation"]
require("raw transfer AUROC", f"{domain['raw_transfer']['uci_to_figshare']['auroc']:.4f}")
require("harmonized transfer AUROC", f"{domain['quantile_harmonized_transfer']['uci_to_figshare']['auroc']:.4f}")
require("raw source accuracy", f"{domain['source_classifier_uci_vs_figshare']['raw_accuracy'] * 100:.2f}%")
require("harmonized source accuracy", f"{domain['source_classifier_uci_vs_figshare']['quantile_harmonized_accuracy'] * 100:.2f}%")

conformal = metrics["subject_grouped_cv_plus_comparison"]["subject_grouped_cv_plus"]
require("CV+ mean coverage", f"{conformal['mean_coverage'] * 100:.2f}%")
require("CV+ mean interval width", f"{conformal['mean_interval_width']:.2f} pts")

edge = metrics["edge_hardware_benchmark"]
require("edge platform", edge["measured_platform"]["os_platform"])
for metric, percentile in (("p50_latency_ms", 50), ("p95_latency_ms", 95), ("p99_latency_ms", 99)):
    require(f"ONNX p{percentile}", f"{edge['onnx_single_sample_inference'][metric]:.4f}")
    require(f"WAV p{percentile}", f"{edge['wav_screening_pipeline'][metric]:.2f}")
require("ONNX peak RSS", f"{edge['memory_profile']['onnx_model_only_peak_rss_mb']:.2f} MB")
require("Streamlit session peak RSS", f"{edge['memory_profile']['streamlit_app_session_peak_rss_mb']:.2f} MB")

print("README headline metrics match artifacts/metrics.json")
