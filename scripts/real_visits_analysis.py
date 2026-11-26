#!/usr/bin/env python3
"""Analysis of Model Performance on Real Clinic Visits (Months 0, 3, 6).

Investigates whether voice biomarkers provide predictive signal when evaluation
is restricted strictly to true clinical examination visits (physical motor UPDRS
assessments) rather than linearly interpolated intermediate daily recordings.

Produces:
1. Subject-wise cross-validation ablation: Time-Only vs Voice-Only vs Voice+Time.
2. Subject-level 95% bootstrap confidence intervals for all metrics.
3. Publication-quality figure: reports/figures/real_vs_interpolated_updrs.png.
4. Serialized results in artifacts/metrics.json under 'real_visits_ablation'.
"""
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.logging import get_logger
from src.utils.metrics import compute_bootstrap_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = get_logger("real_visits_analysis")

VOICE_FEATURES = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA",
    "NHR", "HNR", "RPDE", "DFA", "PPE"
]


def identify_real_clinic_visits(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, Dict[str, float]]]:
    """Identify the 3 real clinical examination visits per subject.

    In the Tsanas et al. (2010) telemonitoring protocol, clinicians physically assessed
    patients at Baseline (Month 0), Month 3 (~90 days), and Month 6 (~180 days).
    Intermediate motor_UPDRS labels were linearly interpolated between these 3 visits.
    """
    all_visit_rows = []
    single_visit_rows = []
    subject_visit_meta = {}

    for subj_id, sdf in df.groupby("subject#"):
        sdf = sdf.sort_values("test_time")
        t = sdf["test_time"].values
        y = sdf["motor_UPDRS"].values

        # Detect the interior knot (Month 3 visit) by minimizing two-line piecewise linear SSE
        best_err = float("inf")
        best_idx = 0
        for k in range(3, len(t) - 3):
            p1 = np.polyfit(t[:k + 1], y[:k + 1], 1)
            p2 = np.polyfit(t[k:], y[k:], 1)
            err = np.sum((y[:k + 1] - np.polyval(p1, t[:k + 1])) ** 2) + np.sum((y[k:] - np.polyval(p2, t[k:])) ** 2)
            if err < best_err:
                best_err = err
                best_idx = k

        t_v0 = t[0]
        y_v0 = y[0]
        t_v3 = t[best_idx]
        y_v3 = y[best_idx]
        t_v6 = t[-1]
        y_v6 = y[-1]

        subject_visit_meta[int(subj_id)] = {
            "t_v0": float(t_v0), "y_v0": float(y_v0),
            "t_v3": float(t_v3), "y_v3": float(y_v3),
            "t_v6": float(t_v6), "y_v6": float(y_v6),
            "knot_rmse": float(np.sqrt(best_err / len(t)))
        }

        # Select all phonations on the 3 visit calendar days
        day_v0 = int(np.floor(t_v0))
        day_v3 = int(np.floor(t_v3))
        day_v6 = int(np.floor(t_v6))

        sdf_copy = sdf.copy()
        sdf_copy["calendar_day"] = np.floor(sdf_copy["test_time"]).astype(int)

        visit_all = sdf_copy[sdf_copy["calendar_day"].isin([day_v0, day_v3, day_v6])]
        all_visit_rows.append(visit_all)

        # Select exactly 1 representative phonation per visit milestone (start, knot, end)
        single_visit_rows.append(sdf.iloc[[0, best_idx, -1]])

    df_all_visits = pd.concat(all_visit_rows).reset_index(drop=True)
    df_single_visits = pd.concat(single_visit_rows).reset_index(drop=True)

    return df_all_visits, df_single_visits, subject_visit_meta


def evaluate_feature_ablation(
    data: pd.DataFrame,
    dataset_name: str,
    random_state: int = 42
) -> Dict[str, Any]:
    """Perform 5-fold subject-wise CV ablation for Time-Only, Voice-Only, and Voice+Time."""
    logger.info(f"Evaluating ablation on '{dataset_name}' (N={len(data)} rows across {data['subject#'].nunique()} subjects)...")
    y = data["motor_UPDRS"].values
    groups = data["subject#"].values
    gkf = GroupKFold(n_splits=5)

    ablation_specs = {
        "Time_Only": ["test_time"],
        "Voice_Only": VOICE_FEATURES,
        "Voice_Plus_Time": VOICE_FEATURES + ["test_time"]
    }

    results = {}

    for feat_name, cols in ablation_specs.items():
        X = data[cols].values

        # Evaluate LightGBM
        oof_lgb = np.zeros(len(y))
        for tr_idx, te_idx in gkf.split(X, y, groups=groups):
            model = lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.05,
                random_state=random_state,
                verbose=-1
            )
            model.fit(X[tr_idx], y[tr_idx])
            oof_lgb[te_idx] = model.predict(X[te_idx])

        mae = float(mean_absolute_error(y, oof_lgb))
        rmse = float(root_mean_squared_error(y, oof_lgb))
        r_val, _ = pearsonr(y, oof_lgb)
        rho_val, _ = spearmanr(y, oof_lgb)

        # Subject-level bootstrap 95% CIs
        unique_subjects = np.unique(groups)
        rng = np.random.default_rng(random_state)
        b_maes = []
        b_pearsons = []

        for _ in range(1000):
            boot_subjs = rng.choice(unique_subjects, size=len(unique_subjects), replace=True)
            boot_idx = np.concatenate([np.where(groups == s)[0] for s in boot_subjs])
            y_b = y[boot_idx]
            p_b = oof_lgb[boot_idx]
            b_maes.append(mean_absolute_error(y_b, p_b))
            if np.std(p_b) > 1e-6 and np.std(y_b) > 1e-6:
                r_b, _ = pearsonr(y_b, p_b)
                b_pearsons.append(r_b)

        mae_ci = [round(float(np.percentile(b_maes, 2.5)), 3), round(float(np.percentile(b_maes, 97.5)), 3)]
        pearson_ci = [
            round(float(np.percentile(b_pearsons, 2.5)), 3) if b_pearsons else 0.0,
            round(float(np.percentile(b_pearsons, 97.5)), 3) if b_pearsons else 0.0
        ]

        results[feat_name] = {
            "n_features": len(cols),
            "mae": round(mae, 3),
            "mae_95_ci": mae_ci,
            "rmse": round(rmse, 3),
            "pearson_r": round(float(r_val), 3),
            "pearson_r_95_ci": pearson_ci,
            "spearman_rho": round(float(rho_val), 3)
        }
        logger.info(f"  {feat_name:16s} | MAE: {mae:.3f} {mae_ci} | Pearson r: {r_val:.3f} {pearson_ci} | Spearman rho: {rho_val:.3f}")

    return results


def plot_real_vs_interpolated(df: pd.DataFrame, subject_visit_meta: Dict[int, Dict[str, float]], output_path: Path):
    """Plot per-subject real vs interpolated UPDRS trajectories for 6 representative subjects."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Generating figure at {output_path}...")

    # Select 6 subjects covering diverse severity levels
    selected_subjects = [1, 2, 3, 5, 7, 9]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=False)
    axes = axes.flatten()

    for idx, subj in enumerate(selected_subjects):
        ax = axes[idx]
        sdf = df[df["subject#"] == subj].sort_values("test_time")
        meta = subject_visit_meta[subj]

        # Daily interpolated points
        ax.plot(
            sdf["test_time"],
            sdf["motor_UPDRS"],
            color="#94a3b8",
            linestyle="-",
            linewidth=1.5,
            label="Daily Telemonitoring (Interpolated)",
            zorder=1
        )
        ax.scatter(
            sdf["test_time"],
            sdf["motor_UPDRS"],
            color="#cbd5e1",
            s=12,
            alpha=0.6,
            zorder=2
        )

        # Real clinical visits (Month 0, Month 3, Month 6)
        visit_t = [meta["t_v0"], meta["t_v3"], meta["t_v6"]]
        visit_y = [meta["y_v0"], meta["y_v3"], meta["y_v6"]]
        visit_labels = ["Month 0 (Base)", "Month 3 (Mid)", "Month 6 (End)"]

        ax.scatter(
            visit_t,
            visit_y,
            color="#e11d48",
            edgecolor="#881337",
            s=90,
            marker="D",
            label="Real In-Clinic Visits",
            zorder=5
        )

        for vt, vy, vlbl in zip(visit_t, visit_y, visit_labels):
            ax.annotate(
                f"{vy:.1f}",
                xy=(vt, vy),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                fontweight="bold",
                color="#881337"
            )

        ax.set_title(f"Subject #{subj} (Age {int(sdf['age'].iloc[0])}, {'M' if sdf['sex'].iloc[0] == 0 else 'F'})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Days Since Inception (test_time)", fontsize=9)
        ax.set_ylabel("motor_UPDRS", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    plt.suptitle(
        "Telemonitoring Cohort (UCI 189): Real Clinical In-Person Visits vs. Intermediate Interpolated Labels\n"
        "Physical motor UPDRS evaluations occurred only at Months 0, 3, and 6; daily intermediate points are exact linear ramps.",
        fontsize=12,
        fontweight="bold",
        y=0.99
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Figure successfully saved to {output_path}")


def main():
    config = load_config()
    raw_path = Path(config["paths"]["telemonitoring_raw"])
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    fig_path = PROJECT_ROOT / "reports" / "figures" / "real_vs_interpolated_updrs.png"

    logger.info("Loading telemonitoring dataset...")
    df = pd.read_csv(raw_path)

    df_all_visits, df_single_visits, subject_visit_meta = identify_real_clinic_visits(df)
    logger.info(f"Extracted {len(df_all_visits)} total recordings across real visit days, and {len(df_single_visits)} single visit milestones.")

    # 1. Ablation on All Phonations recorded on Real Visit Days (N=745)
    res_all = evaluate_feature_ablation(df_all_visits, "Real Visit Days (All Phonations, N=745)", random_state=42)

    # 2. Ablation on Single Recording per Visit Milestone (N=126)
    res_single = evaluate_feature_ablation(df_single_visits, "Single Recording per Real Visit (N=126)", random_state=42)

    # 3. Plot figure
    plot_real_vs_interpolated(df, subject_visit_meta, fig_path)

    # 4. Save to metrics.json
    metrics_path = artifacts_dir / "metrics.json"
    metrics_payload = {}
    if metrics_path.is_file():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics_payload = json.load(f)

    metrics_payload["real_visits_ablation"] = {
        "finding": (
            "When evaluated strictly on real physical clinic visits (Months 0, 3, 6) rather than interpolated daily labels, "
            f"all-phonation voice-only and voice-plus-time correlations are r={res_all['Voice_Only']['pearson_r']:.3f} "
            f"and r={res_all['Voice_Plus_Time']['pearson_r']:.3f} (N=745); for one phonation per visit they are "
            f"r={res_single['Voice_Only']['pearson_r']:.3f} and r={res_single['Voice_Plus_Time']['pearson_r']:.3f} (N=126). "
            "The voice models show weak cross-subject association and do not meaningfully improve the time-only results "
            "on these real-visit subsets. The interpolation analysis therefore does not provide evidence that voice "
            "features estimate absolute motor severity across unseen subjects."
        ),
        "protocol_details": {
            "n_subjects": 42,
            "clinic_visits": "Baseline (Day 0), Month 3 (~Day 90), Month 6 (~Day 180)",
            "cv_scheme": "5-fold Subject-Wise GroupKFold (seed=42)",
            "model": "LightGBM Regressor (100 estimators, max_depth 5, lr 0.05)"
        },
        "all_phonations_on_visit_days_n745": res_all,
        "single_phonation_per_visit_n126": res_single
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    logger.info(f"Updated metrics.json with real_visits_ablation at {metrics_path}")


if __name__ == "__main__":
    main()
