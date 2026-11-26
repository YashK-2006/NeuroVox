#!/usr/bin/env python3
"""Explainability, SHAP attribution, and temporal dynamics script for NeuroVox (Track A).

Generates:
1. SHAP global summary beeswarm and bar importance plots
2. Biomarker-level SHAP aggregation (summed across all temporal representations)
3. Temporal pattern SHAP aggregation (baseline delta vs slope vs lags vs rolling)
4. SHAP feature dependence plots for top acoustic biomarkers
5. Longitudinal patient timelines (observed vs predicted trajectory with prediction intervals)
6. Cross-fold SHAP rank stability matrix (Spearman / Kendall)
7. Permutation importance vs SHAP consistency check
"""
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

mpl_config_dir = Path(os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "neurovox-matplotlib")))
mpl_config_dir.mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import shap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.explain.progression import (
    aggregate_shap_by_base_biomarker,
    aggregate_shap_by_temporal_pattern,
    compute_permutation_importance_summary,
    compute_shap_rank_stability,
    compute_shap_values,
)
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger("explain")

# Plotting aesthetics
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def plot_beeswarm_summary(explanation: shap.Explanation, out_path: Path, max_display: int = 15):
    """Save SHAP's global beeswarm plot."""
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    plt.title("SHAP Global Summary: Feature Impact on motor_UPDRS Predictions", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved SHAP beeswarm plot to {out_path}")


def plot_bar_importance(shap_values: np.ndarray, feature_names: list, out_path: Path, max_display: int = 15):
    """Plot top-15 mean absolute SHAP values."""
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    top_series = pd.Series(mean_abs, index=feature_names).sort_values(ascending=False).head(max_display)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_series.index[::-1], top_series.values[::-1], color="#1C6E63", edgecolor="#0F3D3E")
    ax.set_title(f"Top {max_display} Most Influential Features (Mean |SHAP|)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Mean |SHAP Value| (Impact on motor_UPDRS Points)", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved SHAP bar plot to {out_path}")


def plot_biomarker_aggregation(biomarker_series: pd.Series, out_path: Path):
    """Plot SHAP values aggregated by base vocal biomarker."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(biomarker_series.index[::-1], biomarker_series.values[::-1], color="#0F3D3E", edgecolor="#2FA85A")
    ax.set_title("Vocal Biomarker Importance Aggregated Across All Temporal Dimensions", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Cumulative Mean |SHAP Value| Across All Time Slices", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved biomarker aggregation plot to {out_path}")


def plot_temporal_pattern_aggregation(pattern_series: pd.Series, out_path: Path):
    """Plot SHAP values aggregated by temporal representation type."""
    fig, ax = plt.subplots(figsize=(9, 5))
    palette = sns.color_palette("mako", len(pattern_series))
    ax.barh(pattern_series.index[::-1], pattern_series.values[::-1], color=palette[::-1], edgecolor="#333333")
    ax.set_title("What Drives Predictions: Temporal Pattern Type Attribution", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Cumulative Mean |SHAP Value|", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved temporal pattern plot to {out_path}")


def plot_patient_timeline(
    df: pd.DataFrame,
    subject_id: int,
    model: Any,
    feature_names: list,
    out_path: Path
):
    """Plot individual patient longitudinal trajectory: observed vs predicted with prediction intervals."""
    s_df = df[df["subject#"] == subject_id].sort_values("test_time").copy()
    X_s = s_df[feature_names].values
    point_preds, lower_bounds, upper_bounds = model.predict_intervals(X_s)

    times = s_df["test_time"].values
    actuals = s_df["motor_UPDRS"].values

    fig, ax = plt.subplots(figsize=(11, 5.5))
    # 90% Prediction Interval band
    ax.fill_between(
        times, lower_bounds, upper_bounds,
        color="#1C6E63", alpha=0.20, label="90% Prediction Interval [q0.05, q0.95]"
    )
    # Predicted trajectory
    ax.plot(times, point_preds, color="#1C6E63", linewidth=2.2, label="Model Prediction (Point Estimate)")
    # Ground truth trajectory
    ax.plot(times, actuals, color="#D9534F", linewidth=2.0, linestyle="--", marker="o", markersize=4, label="Actual Clinical UPDRS")

    ax.set_title(f"Patient #{subject_id} Longitudinal Trajectory & Prediction Intervals", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Test Time (Days from Study Baseline)", fontsize=11)
    ax.set_ylabel("motor_UPDRS Score", fontsize=11)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved patient #{subject_id} timeline to {out_path}")


def plot_shap_vs_permutation(shap_series: pd.Series, perm_series: pd.Series, out_path: Path, top_n: int = 12):
    """Compare top features between SHAP and Permutation Importance."""
    top_features = shap_series.head(top_n).index.tolist()
    comp_df = pd.DataFrame({
        "Feature": top_features,
        "SHAP Importance": [shap_series.get(f, 0.0) for f in top_features],
        "Permutation Importance": [max(0, perm_series.get(f, 0.0)) for f in top_features]
    })
    # Normalize for comparison
    comp_df["SHAP (Normalized)"] = comp_df["SHAP Importance"] / comp_df["SHAP Importance"].max()
    comp_df["Permutation (Normalized)"] = comp_df["Permutation Importance"] / max(1e-6, comp_df["Permutation Importance"].max())

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(top_features))
    width = 0.35
    ax.bar(x - width/2, comp_df["SHAP (Normalized)"], width, label="SHAP (TreeExplainer)", color="#1C6E63")
    ax.bar(x + width/2, comp_df["Permutation (Normalized)"], width, label="Permutation Importance", color="#E67E22")

    ax.set_xticks(x)
    ax.set_xticklabels(top_features, rotation=45, ha="right", fontsize=9)
    ax.set_title("Method Agreement: SHAP vs Permutation Importance", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Normalized Relative Importance", fontsize=11)
    ax.legend(frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved SHAP vs Permutation plot to {out_path}")


def main():
    config = load_config()
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    processed_path = Path(config["paths"]["processed_data_dir"]) / "telemonitoring_features.parquet"
    if not processed_path.is_file():
        logger.info("Processed features not found on disk, running feature engineering...")
        raw_df = pd.read_csv(config["paths"]["telemonitoring_raw"])
        from src.features.progression import engineer_progression_features
        df_feat = engineer_progression_features(raw_df, config=config)
        df_feat.to_parquet(processed_path, index=False)
    else:
        df_feat = pd.read_parquet(processed_path)

    # Load model and feature list
    model_path = artifacts_dir / "progression_model.joblib"
    model = joblib.load(model_path)

    with open(artifacts_dir / "progression_features.json", "r", encoding="utf-8") as f:
        feature_names = json.load(f)["features"]

    X = df_feat[feature_names].values
    y = df_feat["target_t1_nowcast"].values
    groups = df_feat["subject#"].values

    logger.info(f"Computing SHAP TreeExplainer across all {len(X)} records...")
    explainer, shap_values, explanation = compute_shap_values(model, X, feature_names)

    # 1. Global Beeswarm & Bar Plots
    plot_beeswarm_summary(explanation, figures_dir / "shap_summary_beeswarm.png")
    plot_bar_importance(shap_values, feature_names, figures_dir / "shap_bar_importance.png")

    # 2. Aggregations
    base_biomarkers = config["features"]["base_voice_features"]
    biomarker_series = aggregate_shap_by_base_biomarker(shap_values, feature_names, base_biomarkers)
    plot_biomarker_aggregation(biomarker_series, figures_dir / "shap_biomarker_aggregation.png")

    pattern_series = aggregate_shap_by_temporal_pattern(shap_values, feature_names)
    plot_temporal_pattern_aggregation(pattern_series, figures_dir / "shap_temporal_pattern_aggregation.png")

    # 3. Patient Timelines (e.g. Subject 1 and Subject 7)
    plot_patient_timeline(df_feat, subject_id=1, model=model, feature_names=feature_names, out_path=figures_dir / "patient_timeline_subject_1.png")
    plot_patient_timeline(df_feat, subject_id=7, model=model, feature_names=feature_names, out_path=figures_dir / "patient_timeline_subject_7.png")

    # 4. Cross-fold SHAP Stability Analysis
    logger.info("Computing cross-fold SHAP ranking stability across 5 folds...")
    stability_metrics = compute_shap_rank_stability(X, y, groups, feature_names, n_splits=5, random_state=config["project"]["random_seed"])
    logger.info(f"SHAP Stability Spearman rho: {stability_metrics['mean_spearman_rho']:.3f} ± {stability_metrics['std_spearman_rho']:.3f}")

    # 5. Permutation Importance Check
    logger.info("Computing permutation importance check on sample...")
    sub_idx = np.random.default_rng(42).choice(len(X), size=min(1200, len(X)), replace=False)
    perm_series = compute_permutation_importance_summary(model, X[sub_idx], y[sub_idx], feature_names, n_repeats=3)
    mean_abs_shap = pd.Series(np.mean(np.abs(shap_values), axis=0), index=feature_names).sort_values(ascending=False)
    plot_shap_vs_permutation(mean_abs_shap, perm_series, figures_dir / "shap_vs_permutation_importance.png")

    # Update metrics.json with explainability stability metrics
    metrics_path = artifacts_dir / "metrics.json"
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    metrics_data["explainability"] = {
        "stability": stability_metrics,
        "global_shap_records": int(len(X)),
        "global_shap_sampling": "all records",
        "top_5_base_biomarkers": biomarker_series.head(5).to_dict(),
        "temporal_pattern_contributions": pattern_series.to_dict()
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)

    logger.info("Explainability figures and stability payload generated successfully.")


if __name__ == "__main__":
    main()
