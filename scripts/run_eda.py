#!/usr/bin/env python3
"""Exploratory Data Analysis script for UCI Telemonitoring Dataset.

Generates:
1. UPDRS progression trajectories across all 42 patients
2. Acoustic feature correlation heatmap and hierarchical clustering
3. VIF (Variance Inflation Factor) analysis highlighting mathematical redundancy
4. Figures saved to reports/figures/
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger("eda")

# Styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]


def plot_updrs_trajectories(df: pd.DataFrame, out_path: Path):
    """Plot motor_UPDRS progression over time for all 42 subjects."""
    fig, ax = plt.subplots(figsize=(10, 6))
    import matplotlib as mpl
    cmap = mpl.colormaps["viridis"].resampled(df["subject#"].nunique())

    for idx, (subj, group) in enumerate(df.groupby("subject#")):
        group_sorted = group.sort_values("test_time")
        ax.plot(
            group_sorted["test_time"],
            group_sorted["motor_UPDRS"],
            alpha=0.45,
            linewidth=1.2,
            color=cmap(idx),
        )

    # Plot cohort mean trajectory
    time_bins = np.linspace(df["test_time"].min(), df["test_time"].max(), 30)
    df_copy = df.copy()
    df_copy["time_bin"] = pd.cut(df_copy["test_time"], bins=time_bins)
    mean_traj = df_copy.groupby("time_bin", observed=False)["motor_UPDRS"].mean()
    bin_centers = 0.5 * (time_bins[:-1] + time_bins[1:])
    ax.plot(bin_centers, mean_traj, color="#D9534F", linewidth=3.0, label="Cohort Mean Trajectory", linestyle="--")

    ax.set_title("Longitudinal motor_UPDRS Trajectories (N=42 Subjects)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Test Time (Days from Study Baseline)", fontsize=11)
    ax.set_ylabel("motor_UPDRS Severity Score", fontsize=11)
    ax.set_ylim(0, 45)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved trajectory plot to {out_path}")


def plot_correlation_and_clustering(df: pd.DataFrame, features: list, out_path: Path):
    """Plot correlation heatmap and dendrogram for the 16 base vocal features."""
    corr = df[features].corr()
    
    g = sns.clustermap(
        corr,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        figsize=(11, 10),
        linewidths=0.5,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        cbar_pos=(0.02, 0.82, 0.03, 0.15),
    )
    g.fig.suptitle("Hierarchical Clustering of Vocal Biomarkers (Telemonitoring)", fontsize=13, fontweight="bold", y=1.02)
    g.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(g.fig)
    logger.info(f"Saved correlation clustermap to {out_path}")


def plot_vif_analysis(df: pd.DataFrame, features: list, out_path: Path):
    """Compute and plot Variance Inflation Factors highlighting collinearity."""
    X = df[features].dropna().values
    vifs = [variance_inflation_factor(X, i) for i in range(len(features))]
    vif_series = pd.Series(vifs, index=features).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    # Log scale due to extreme values in DDA/APQ3 and DDP/RAP
    bars = ax.barh(vif_series.index[::-1], np.log10(vif_series.values[::-1]), color="#1C6E63", edgecolor="#0F3D3E")
    
    # Threshold lines: VIF=5 (log10=0.7) and VIF=10 (log10=1.0)
    ax.axvline(x=np.log10(5), color="#E67E22", linestyle=":", linewidth=1.5, label="VIF = 5 (Moderate)")
    ax.axvline(x=np.log10(10), color="#E74C3C", linestyle="--", linewidth=1.5, label="VIF = 10 (High)")

    ax.set_title("Variance Inflation Factor (log10 scale) - Multicollinearity Check", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("log10(VIF)", fontsize=11)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved VIF plot to {out_path}")
    return vif_series


def main():
    config = load_config()
    tele_path = Path(config["paths"]["telemonitoring_raw"])
    figures_dir = Path(config["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(tele_path)
    base_features = config["features"]["base_voice_features"]

    logger.info(f"Running EDA on {len(df)} rows across {df['subject#'].nunique()} subjects...")
    plot_updrs_trajectories(df, figures_dir / "eda_updrs_trajectories.png")
    plot_correlation_and_clustering(df, base_features, figures_dir / "eda_correlation_clustermap.png")
    vifs = plot_vif_analysis(df, base_features, figures_dir / "eda_vif_analysis.png")

    logger.info("Top VIF features (extreme multicollinearity):")
    for feat, val in vifs.head(6).items():
        logger.info(f"  {feat:15s}: VIF = {val:14.2f}")


if __name__ == "__main__":
    main()
