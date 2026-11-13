#!/usr/bin/env python3
"""Evaluation and summary reporting script for NeuroVox.

Reads artifacts/metrics.json and formats the comprehensive results report
for both Track A (Progression) and Track B (Screening).
"""
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger("evaluate")


def generate_evaluation_report():
    config = load_config()
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    metrics_path = artifacts_dir / "metrics.json"

    if not metrics_path.is_file():
        logger.error(f"Metrics payload not found at {metrics_path}. Please run training first.")
        return 1

    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("\n" + "=" * 90)
    print("NEUROVOX SYSTEM COMPREHENSIVE BENCHMARK REPORT")
    print("=" * 90)
    meta = data.get("metadata", {})
    print(f"Project:     {meta.get('project', 'NeuroVox')} (v{meta.get('version', '2.0.0')})")
    print(f"Timestamp:   {meta.get('timestamp', 'N/A')}")
    print(f"Seed:        {meta.get('random_seed', 42)}")
    print(f"Disclaimer:  {meta.get('disclaimer', 'Academic prototype only')}")
    print("-" * 90)

    # 1. Track A: Subject-Wise CV (Nowcast motor_UPDRS)
    print("\n[TRACK A: SUBJECT-WISE 5-FOLD CROSS-VALIDATION (Target: Nowcast motor_UPDRS)]")
    print(f"{'Model / Baseline':<28} | {'MAE (Mean±SD)':<16} | {'RMSE (Mean±SD)':<16} | {'R²':<8} | {'Spearman ρ':<10}")
    print("-" * 90)
    for model_name, s in data.get("subject_wise_cv", {}).items():
        if model_name == "Quantile_Uncertainty":
            continue
        mae_str = f"{s.get('mae_mean', 0):.3f} ± {s.get('mae_std', 0):.3f}"
        rmse_str = f"{s.get('rmse_mean', 0):.3f} ± {s.get('rmse_std', 0):.3f}"
        r2_str = f"{s.get('r2_mean', 0):.3f}"
        rho_str = f"{s.get('spearman_rho_mean', 0):.3f}"
        print(f"{model_name:<28} | {mae_str:<16} | {rmse_str:<16} | {r2_str:<8} | {rho_str:<10}")

    uncert = data.get("uncertainty", {})
    print("-" * 90)
    print(f"Quantile Uncertainty (90% Interval): Empirical Coverage = {uncert.get('empirical_coverage', 0)*100:.1f}%, Mean Width = {uncert.get('mean_interval_width', 0):.2f} pts")

    # 2. Track A: Temporal Forward-Chaining
    print("\n[TRACK A: TEMPORAL FORWARD-CHAINING (Train: days <= 90 on 80% subjs, Test: days > 90 on 20% subjs)]")
    print(f"{'Model / Baseline':<28} | {'MAE':<10} | {'RMSE':<10} | {'R²':<10} | {'Spearman ρ':<10}")
    print("-" * 90)
    for m_name, s in data.get("temporal_forward_chaining", {}).items():
        print(f"{m_name:<28} | {s.get('mae', 0):<10.3f} | {s.get('rmse', 0):<10.3f} | {s.get('r2', 0):<10.3f} | {s.get('spearman_rho', 0):<10.3f}")

    # 3. Track A: Feature Ablation
    print("\n[TRACK A: FEATURE SET ABLATION]")
    print(f"{'Feature Configuration':<36} | {'N Feats':<8} | {'MAE':<10} | {'RMSE':<10} | {'Spearman ρ':<10}")
    print("-" * 90)
    for cfg_name, s in data.get("feature_ablation", {}).items():
        print(f"{cfg_name:<36} | {s.get('n_features', 0):<8} | {s.get('mae', 0):<10.3f} | {s.get('rmse', 0):<10.3f} | {s.get('spearman_rho', 0):<10.3f}")

    # 4. Track A: T2 28-day Forecast
    t2 = data.get("t2_forecast_28d", {})
    print("\n[TRACK A: TARGET T2 - 28-DAY MOTOR PROGRESSION CHANGE FORECAST (Δ motor_UPDRS)]")
    print(f"Target Distribution: Mean = {t2.get('target_mean', 0):.3f}, SD = {t2.get('target_std', 0):.3f} points")
    print(f"Mean Baseline:       MAE = {t2.get('mean_baseline', {}).get('mae', 0):.3f}, RMSE = {t2.get('mean_baseline', {}).get('rmse', 0):.3f}")
    print(f"LightGBM Forecast:   MAE = {t2.get('lightgbm_forecast', {}).get('mae', 0):.3f}, RMSE = {t2.get('lightgbm_forecast', {}).get('rmse', 0):.3f}, Spearman ρ = {t2.get('lightgbm_forecast', {}).get('spearman_rho', 0):.3f}")

    # 5. Track B: Screening Classifier
    scr = data.get("track_b_screening", {})
    opt_m = scr.get("metrics_at_optimal_threshold", {})
    def_m = scr.get("metrics_at_default_threshold", {})
    print("\n[TRACK B: VOICE SCREENING CLASSIFIER (UCI 174, 32 Subjects, Subject-Wise CV)]")
    print(f"Optimal Decision Threshold: {scr.get('optimal_threshold', 0.50):.2f}")
    print(f"Metrics (Optimal Threshold): AUROC = {opt_m.get('auroc', 0):.4f}, PR-AUC = {opt_m.get('pr_auc', 0):.4f}, Bal. Acc = {opt_m.get('balanced_accuracy', 0)*100:.1f}%, Sens = {opt_m.get('sensitivity', 0)*100:.1f}%, Spec = {opt_m.get('specificity', 0)*100:.1f}%")
    print(f"Metrics (Default 0.50 Thresh): AUROC = {def_m.get('auroc', 0):.4f}, PR-AUC = {def_m.get('pr_auc', 0):.4f}, Bal. Acc = {def_m.get('balanced_accuracy', 0)*100:.1f}%, Sens = {def_m.get('sensitivity', 0)*100:.1f}%, Spec = {def_m.get('specificity', 0)*100:.1f}%")
    print(f"Calibration Brier Score:      Raw = {scr.get('brier_score_raw', 0):.4f} -> Calibrated = {scr.get('brier_score_calibrated', 0):.4f}")

    # 6. Data Source Confounding
    ds = scr.get("domain_shift", {}).get("data_source_leakage_experiment", {})
    print(f"Data-Source Leakage Acc:      {ds.get('source_classification_accuracy', 0)*100:.2f}% (Chance level = 50.0%)")

    # 7. Explainability Stability
    exp = data.get("explainability", {})
    stab = exp.get("stability", {})
    print("\n[EXPLAINABILITY & STABILITY]")
    print(f"SHAP Cross-Fold Stability:   Mean Spearman ρ = {stab.get('mean_spearman_rho', 0):.3f} ± {stab.get('std_spearman_rho', 0):.3f}")
    print(f"Top 5 Biomarkers:            {list(exp.get('top_5_base_biomarkers', {}).keys())}")
    print("=" * 90 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(generate_evaluation_report())
