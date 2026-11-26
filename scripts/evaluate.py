#!/usr/bin/env python3
"""Evaluation and summary reporting script for NeuroVox (v2.2).

Reads artifacts/metrics.json and formats the comprehensive results report
for Track A (Progression, Conformal Prediction, Personalized Setup, Ablation)
and Track B (Screening & Domain Shift).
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

    print("\n" + "=" * 92)
    print("NEUROVOX SYSTEM COMPREHENSIVE BENCHMARK REPORT (v2.2)")
    print("=" * 92)
    meta = data.get("metadata", {})
    print(f"Project:     {meta.get('project', 'NeuroVox')} (v{meta.get('version', '2.2.0')})")
    print(f"Timestamp:   {meta.get('timestamp', 'N/A')}")
    print(f"Seed:        {meta.get('random_seed', 42)}")
    print(f"Disclaimer:  {meta.get('disclaimer', 'Academic prototype only')}")
    print("-" * 92)

    # 1. Track A: Subject-Wise CV (Nowcast motor_UPDRS)
    print("\n[TRACK A: SUBJECT-WISE 5-FOLD CROSS-VALIDATION (Target T1: Nowcast motor_UPDRS)]")
    print(f"{'Model / Baseline':<28} | {'MAE (Mean±SD)':<16} | {'RMSE (Mean±SD)':<16} | {'R²':<8} | {'Spearman ρ':<10}")
    print("-" * 92)
    for model_name, s in data.get("subject_wise_cv", {}).items():
        if model_name == "Quantile_Uncertainty":
            continue
        mae_str = f"{s.get('mae_mean', 0):.3f} ± {s.get('mae_std', 0):.3f}"
        rmse_str = f"{s.get('rmse_mean', 0):.3f} ± {s.get('rmse_std', 0):.3f}"
        r2_str = f"{s.get('r2_mean', 0):.3f}"
        rho_str = f"{s.get('spearman_rho_mean', 0):.3f}"
        print(f"{model_name:<28} | {mae_str:<16} | {rmse_str:<16} | {r2_str:<8} | {rho_str:<10}")

    # 2. Subject-Grouped Conformal Prediction
    cp = data.get("subject_grouped_cv_plus_comparison", {}).get("subject_grouped_cv_plus", {})
    print("-" * 92)
    print("Subject-Grouped 4-Fold CV+ (not classical LOSO Jackknife+):")
    print(f"  Empirical Coverage: {cp.get('mean_coverage', 0)*100:.2f}% ± {cp.get('std_coverage', 0)*100:.2f}% | Mean Width: {cp.get('mean_interval_width', 0):.2f} UPDRS points")

    # 3. Personalised Progression Setup
    pers = data.get("personalised_progression", {})
    print("\n[TRACK A: PERSONALISED PROGRESSION SETUP (Target: Δ motor_UPDRS from baseline week)]")
    print(f"Target Distribution: Mean = {pers.get('target_mean', 0):.3f}, SD = {pers.get('target_std', 0):.3f} points")
    print(f"{'Model / Baseline':<28} | {'MAE':<8} | {'RMSE':<8} | {'R²':<8} | {'Spearman ρ':<10} | {'95% CI (MAE)':<14}")
    print("-" * 92)
    for b_name, s in pers.get("benchmark", {}).items():
        ci_str = f"[{s.get('bootstrap_ci_95_mae', [0,0])[0]:.2f}, {s.get('bootstrap_ci_95_mae', [0,0])[1]:.2f}]"
        print(f"{b_name:<28} | {s.get('mae', 0):<8.3f} | {s.get('rmse', 0):<8.3f} | {s.get('r2', 0):<8.3f} | {s.get('spearman_rho', 0):<10.3f} | {ci_str:<14}")

    # 4. Time vs Voice Ablation
    print("\n[TRACK A: ABLATION - TIME-ONLY VS VOICE-TRAJECTORY FEATURES]")
    abl = pers.get("ablation_voice_vs_time", {})
    for cfg_name, s in abl.items():
        if cfg_name == "finding":
            continue
        print(f"  {cfg_name:<50}: MAE = {s.get('mae', 0):.3f}, RMSE = {s.get('rmse', 0):.3f}, Spearman ρ = {s.get('spearman_rho', 0):.3f}")
    print(f"  >> Finding: {abl.get('finding', '')}")

    # 5. Track A: T2 28-Day Forecast
    t2 = data.get("t2_28d_forecast_comprehensive", {})
    print("\n[TRACK A: TARGET T2 - 28-DAY MOTOR PROGRESSION CHANGE FORECAST (Δ motor_UPDRS)]")
    print(f"Target Distribution: Mean = {t2.get('target_mean', 0):.3f}, SD = {t2.get('target_std', 0):.3f} points (N={t2.get('n_samples', 0)})")
    print("Subject-Wise CV:")
    for m_name, s in t2.get("subject_wise_cv", {}).items():
        print(f"  {m_name:<20}: MAE = {s.get('mae_mean', 0):.3f} ± {s.get('mae_std', 0):.3f}, Spearman ρ = {s.get('spearman_rho_mean', 0):.3f}")
    print("Temporal CV (Train <= 90d, Test > 90d):")
    for m_name, s in t2.get("temporal_cv", {}).items():
        print(f"  {m_name:<20}: MAE = {s.get('mae', 0):.3f}, Spearman ρ = {s.get('spearman_rho', 0):.3f}")

    # 6. Track A: T3 Progression Velocity Classification
    t3 = data.get("t3_progression_classification", {})
    print("\n[TRACK A: TARGET T3 - PROGRESSION VELOCITY CLASSIFICATION (Rapid vs Slow Progressors)]")
    print(f"Subject-Wise CV (Positive Class Prevalence = {t3.get('positive_class_ratio', 0)*100:.1f}%):")
    for m_name, s in t3.get("subject_wise_cv", {}).items():
        print(f"  {m_name:<22}: AUROC = {s.get('auroc', 0):.4f}, PR-AUC = {s.get('pr_auc', 0):.4f}, Bal. Acc = {s.get('balanced_accuracy', 0)*100:.1f}%, Sens = {s.get('sensitivity', 0)*100:.1f}%, Spec = {s.get('specificity', 0)*100:.1f}%")
    print(f"Temporal CV: Random Forest AUROC = {t3.get('temporal_cv', {}).get('Random_Forest', {}).get('auroc', 0):.4f}")

    # 7. Track B: Screening Classifier
    scr = data.get("track_b_screening", {})
    opt_m = scr.get("metrics_at_optimal_threshold", {})
    print("\n[TRACK B: VOICE SCREENING CLASSIFIER (UCI 174, Subject-Wise CV)]")
    demographics = scr.get("dataset_demographics", {})
    print(f"Parsed Subject Tokens:       {scr.get('n_subjects', 32)} unique subjects; PD prevalence={demographics.get('pd_prevalence_by_subjects', 0):.3f} by subject")
    print(f"Nested Mean Decision Threshold: {scr.get('mean_nested_threshold', scr.get('optimal_threshold', 0.50)):.3f}")
    print(f"Metrics (Optimal Threshold): AUROC = {opt_m.get('auroc', 0):.4f}, PR-AUC = {opt_m.get('pr_auc', 0):.4f}, Bal. Acc = {opt_m.get('balanced_accuracy', 0)*100:.1f}%, Sens = {opt_m.get('sensitivity', 0)*100:.1f}%, Spec = {opt_m.get('specificity', 0)*100:.1f}%")
    print(f"AUROC chance line:            {demographics.get('auroc_chance_baseline', 0.5):.1f}")
    ci = scr.get("bootstrap_ci_95_nested_threshold", {})
    if ci:
        print("Subject bootstrap 95% CIs:    " + ", ".join(f"{name} [{bounds[0]:.3f}, {bounds[1]:.3f}]" for name, bounds in ci.items()))
    transfer = scr.get("domain_shift", {}).get("cross_dataset_transfer_and_harmonisation", {})
    raw_transfer = transfer.get("raw_transfer", {}).get("uci_to_figshare", {})
    harm_transfer = transfer.get("quantile_harmonized_transfer", {}).get("uci_to_figshare", {})
    source = transfer.get("source_classifier_uci_vs_figshare", {})
    if raw_transfer and harm_transfer:
        print(f"UCI→Figshare AUROC: raw {raw_transfer.get('auroc', 0):.4f} {raw_transfer.get('bootstrap_ci_95', [])}; quantile {harm_transfer.get('auroc', 0):.4f} {harm_transfer.get('bootstrap_ci_95', [])}")
        print(f"UCI/Figshare source classifier accuracy: {source.get('raw_accuracy', 0)*100:.2f}% raw → {source.get('quantile_harmonized_accuracy', 0)*100:.2f}% quantile; chance={source.get('chance_level', 0.5)*100:.1f}%")
    print(f"Calibration Brier Score:     Raw = {scr.get('brier_score_raw', 0):.4f} -> Calibrated = {scr.get('brier_score_calibrated', 0):.4f}")

    # 8. Data Source Confounding
    ds = scr.get("domain_shift", {}).get("data_source_leakage_experiment", {})
    print(f"Data-Source Confounding Acc: {ds.get('source_classification_accuracy', 0)*100:.2f}% (Chance level = 50.0%)")
    print("=" * 92 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(generate_evaluation_report())
