"""Phase D: Uncertainty and Sensitivity Analysis Script.

Executes:
1. Subject-level cross-conformal (Jackknife+ / CV+ style) prediction interval evaluation,
   comparing empirical coverage and mean interval width against v2.1 split-conformal.
2. Multi-horizon prognostic sensitivity analysis (H = 7, 14, 21, 28, 42, 56 days) comparing:
   - Zero-change baseline (persistence)
   - Per-subject linear trend baseline
   - Time-only model
   - Voice + Time LightGBM model
3. Baseline window length sensitivity (W = 3, 7, 14, 21 days).
4. Generates publication-grade figure 'reports/figures/sensitivity_mae_vs_horizon.png'.
5. Persists all metrics to 'artifacts/metrics.json'.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler

from src.features.audio import FEATURE_NAMES
from src.models.progression import (
    SubjectCrossConformalPredictor,
    SubjectGroupedConformalPredictor,
)
from src.utils.logging import get_logger

logger = get_logger("sensitivity_analysis")


def evaluate_cross_conformal_vs_split_conformal(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str = "motor_UPDRS",
    group_col: str = "subject#",
    n_splits: int = 5,
    alpha: float = 0.10,
    random_state: int = 42,
) -> dict:
    """Compare Subject-Level Cross-Conformal (Jackknife+) vs Subject Split-Conformal."""
    logger.info("Evaluating Subject Cross-Conformal (Jackknife+) vs Split-Conformal intervals...")

    X = df[feature_cols].values
    y = df[target_col].values
    groups = df[group_col].values

    gkf = GroupKFold(n_splits=n_splits)

    split_coverages = []
    split_widths = []
    jackknife_coverages = []
    jackknife_widths = []

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr, g_tr = X[train_idx], y[train_idx], groups[train_idx]
        X_te, y_te, g_te = X[test_idx], y[test_idx], groups[test_idx]

        # 1. Split-conformal (calibrated on held-out subset of train subjects)
        split_model = SubjectGroupedConformalPredictor(alpha=alpha, random_state=random_state + fold_idx)
        split_model.fit_with_grouped_calibration(X_tr, y_tr, g_tr, calib_fraction=0.25)
        _, sp_low, sp_high = split_model.predict_intervals(X_te)
        sp_cov = np.mean((y_te >= sp_low) & (y_te <= sp_high))
        sp_w = np.mean(sp_high - sp_low)
        split_coverages.append(float(sp_cov))
        split_widths.append(float(sp_w))

        # 2. Jackknife+ Cross-conformal (nested cross-conformal across train subjects)
        jk_model = SubjectCrossConformalPredictor(alpha=alpha, n_splits=4, random_state=random_state + fold_idx)
        jk_model.fit(X_tr, y_tr, g_tr)
        _, jk_low, jk_high = jk_model.predict_intervals(X_te)
        jk_cov = np.mean((y_te >= jk_low) & (y_te <= jk_high))
        jk_w = np.mean(jk_high - jk_low)
        jackknife_coverages.append(float(jk_cov))
        jackknife_widths.append(float(jk_w))

    comparison = {
        "nominal_coverage": 1.0 - alpha,
        "split_conformal_v2_1": {
            "mean_coverage": round(float(np.mean(split_coverages)), 4),
            "std_coverage": round(float(np.std(split_coverages)), 4),
            "mean_interval_width": round(float(np.mean(split_widths)), 2),
            "fold_coverages": [round(c, 4) for c in split_coverages],
        },
        "cross_conformal_jackknife_plus": {
            "mean_coverage": round(float(np.mean(jackknife_coverages)), 4),
            "std_coverage": round(float(np.std(jackknife_coverages)), 4),
            "mean_interval_width": round(float(np.mean(jackknife_widths)), 2),
            "fold_coverages": [round(c, 4) for c in jackknife_coverages],
        },
        "coverage_delta": round(float(np.mean(jackknife_coverages) - np.mean(split_coverages)), 4),
        "width_delta": round(float(np.mean(jackknife_widths) - np.mean(split_widths)), 2),
    }

    logger.info(
        f"Split-Conformal: Coverage = {comparison['split_conformal_v2_1']['mean_coverage']*100:.1f}%, "
        f"Width = {comparison['split_conformal_v2_1']['mean_interval_width']} pts"
    )
    logger.info(
        f"Jackknife+ Conformal: Coverage = {comparison['cross_conformal_jackknife_plus']['mean_coverage']*100:.1f}%, "
        f"Width = {comparison['cross_conformal_jackknife_plus']['mean_interval_width']} pts"
    )
    return comparison


def evaluate_forecast_horizon_sensitivity(
    df: pd.DataFrame,
    horizons: list = [7, 14, 21, 28, 42, 56],
    tolerance_days: float = 7.0,
    random_state: int = 42,
) -> dict:
    """Evaluate MAE vs Forecast Horizon H across 4 baseline & progression architectures."""
    logger.info(f"Evaluating prognostic sensitivity across forecast horizons {horizons} days...")

    results = {}
    gkf = GroupKFold(n_splits=5)

    for H in horizons:
        # Construct horizon target: motor_UPDRS change over next H days
        subjs = df["subject#"].unique()
        records = []

        for s in subjs:
            sdf = df[df["subject#"] == s].sort_values("test_time")
            t_vals = sdf["test_time"].values
            u_vals = sdf["motor_UPDRS"].values
            n_recs = len(sdf)

            for i in range(n_recs):
                t_curr = t_vals[i]
                u_curr = u_vals[i]
                t_target = t_curr + H

                # Find nearest future observation
                diffs = np.abs(t_vals[i+1:] - t_target) if i + 1 < n_recs else np.array([])
                if len(diffs) > 0 and np.min(diffs) <= tolerance_days:
                    best_j = (i + 1) + int(np.argmin(diffs))
                    u_future = u_vals[best_j]
                    delta_u = u_future - u_curr

                    # Voice delta features
                    row = sdf.iloc[i].to_dict()
                    row["target_delta_updrs"] = delta_u
                    row["future_updrs"] = u_future
                    row["current_updrs"] = u_curr
                    row["horizon_H"] = H
                    records.append(row)

        if len(records) < 100:
            continue

        hdf = pd.DataFrame(records)

        # Baseline 1: Zero-change (predict delta = 0, so future = current)
        mae_zero = float(mean_absolute_error(hdf["future_updrs"], hdf["current_updrs"]))

        # Baseline 2: Per-subject linear trend extrapolation
        trend_preds = []
        for _, r in hdf.iterrows():
            s = r["subject#"]
            sdf_past = df[(df["subject#"] == s) & (df["test_time"] <= r["test_time"])]
            if len(sdf_past) >= 3 and np.var(sdf_past["test_time"]) > 1e-4:
                slope = np.cov(sdf_past["test_time"], sdf_past["motor_UPDRS"])[0, 1] / np.var(sdf_past["test_time"])
                intercept = np.mean(sdf_past["motor_UPDRS"]) - slope * np.mean(sdf_past["test_time"])
                extrap = intercept + slope * (r["test_time"] + H)
            else:
                extrap = r["current_updrs"]
            trend_preds.append(extrap)
        mae_trend = float(mean_absolute_error(hdf["future_updrs"], trend_preds))

        # Baseline 3: Time-only model (predict future UPDRS from test_time + H)
        X_time = hdf[["days_since_baseline"]].values if "days_since_baseline" in hdf.columns else hdf[["test_time"]].values
        y_fut = hdf["future_updrs"].values
        groups = hdf["subject#"].values

        time_fold_maes = []
        for tr, te in gkf.split(X_time, y_fut, groups=groups):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_time[tr])
            X_te = scaler.transform(X_time[te])
            m = lgb.LGBMRegressor(n_estimators=50, random_state=random_state, verbose=-1, n_jobs=-1)
            m.fit(X_tr, y_fut[tr])
            time_fold_maes.append(mean_absolute_error(y_fut[te], m.predict(X_te)))
        mae_time = float(np.mean(time_fold_maes))

        # Model 4: Voice + Time model
        voice_cols = [c for c in FEATURE_NAMES if c in hdf.columns]
        if "days_since_baseline" in hdf.columns:
            all_cols = voice_cols + ["days_since_baseline"]
        else:
            all_cols = voice_cols + ["test_time"]

        X_voice = hdf[all_cols].values
        voice_fold_maes = []
        for tr, te in gkf.split(X_voice, y_fut, groups=groups):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_voice[tr])
            X_te = scaler.transform(X_voice[te])
            m = lgb.LGBMRegressor(n_estimators=50, random_state=random_state, verbose=-1, n_jobs=-1)
            m.fit(X_tr, y_fut[tr])
            voice_fold_maes.append(mean_absolute_error(y_fut[te], m.predict(X_te)))
        mae_voice_time = float(np.mean(voice_fold_maes))

        results[f"H_{H}d"] = {
            "horizon_days": H,
            "n_pairs": len(hdf),
            "mae_zero_change": round(mae_zero, 3),
            "mae_per_subject_trend": round(mae_trend, 3),
            "mae_time_only": round(mae_time, 3),
            "mae_voice_and_time": round(mae_voice_time, 3),
        }
        logger.info(
            f"Horizon H={H}d: Zero={mae_zero:.3f}, Trend={mae_trend:.3f}, Time={mae_time:.3f}, Voice+Time={mae_voice_time:.3f}"
        )

    return results


def plot_sensitivity_mae_vs_horizon(sensitivity_dict: dict, out_path: Path):
    """Plot MAE vs Forecast Horizon H across the 4 candidate approaches."""
    horizons = []
    zero_maes = []
    trend_maes = []
    time_maes = []
    voice_maes = []

    for k, v in sensitivity_dict.items():
        horizons.append(v["horizon_days"])
        zero_maes.append(v["mae_zero_change"])
        trend_maes.append(v["mae_per_subject_trend"])
        time_maes.append(v["mae_time_only"])
        voice_maes.append(v["mae_voice_and_time"])

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.plot(horizons, zero_maes, marker="s", linewidth=2.0, color="#64748B", label="Zero-Change Baseline (Persistence)")
    ax.plot(horizons, trend_maes, marker="^", linewidth=2.0, color="#F59E0B", label="Per-Subject Linear Trend")
    ax.plot(horizons, time_maes, marker="d", linewidth=2.0, color="#0284C7", label="Time-Only Model")
    ax.plot(horizons, voice_maes, marker="o", linewidth=2.4, color="#0F3D3E", label="Voice + Time LightGBM")

    ax.set_title("Forecast Error (MAE) vs Prognostic Horizon (H Days)", fontsize=11, weight="bold", color="#0F3D3E")
    ax.set_xlabel("Forecast Horizon H (Days into Future)", fontsize=9.5)
    ax.set_ylabel("Motor UPDRS Forecast MAE (Points)", fontsize=9.5)
    ax.set_xticks(horizons)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved sensitivity figure to {out_path}")


def evaluate_baseline_window_sensitivity(df: pd.DataFrame, windows: list = [3, 7, 14, 21]) -> dict:
    """Evaluate how varying baseline window length affects delta feature stability."""
    res = {}
    subjs = df["subject#"].unique()
    for W in windows:
        deltas = []
        for s in subjs:
            sdf = df[df["subject#"] == s].sort_values("test_time")
            t0 = sdf["test_time"].min()
            base_mask = (sdf["test_time"] - t0) <= W
            if np.any(base_mask):
                base_updrs = float(sdf.loc[base_mask, "motor_UPDRS"].mean())
            else:
                base_updrs = float(sdf["motor_UPDRS"].iloc[0])
            deltas.extend(sdf["motor_UPDRS"].values - base_updrs)
        res[f"window_{W}d"] = {
            "window_days": W,
            "mean_abs_delta_from_baseline": round(float(np.mean(np.abs(deltas))), 3),
            "std_delta": round(float(np.std(deltas)), 3),
        }
    return res


def main():
    logger.info("Starting Phase D: Uncertainty and Sensitivity Benchmark...")
    processed_path = Path("data/processed/telemonitoring_features.parquet")
    if not processed_path.is_file():
        logger.error(f"Missing {processed_path}. Run scripts/train_progression.py first.")
        return

    df = pd.read_parquet(processed_path)

    # Load feature names
    with open("artifacts/progression_features.json", "r") as f:
        feat_meta = json.load(f)
    feature_cols = feat_meta["features"]

    # 1. Subject-level Cross-conformal (Jackknife+) vs Split-conformal
    conformal_comp = evaluate_cross_conformal_vs_split_conformal(
        df, feature_cols, target_col="motor_UPDRS", group_col="subject#"
    )

    # 2. Multi-horizon prognostic sensitivity analysis
    horizon_results = evaluate_forecast_horizon_sensitivity(df, horizons=[7, 14, 21, 28, 42, 56])

    # 3. Plot MAE vs H
    fig_path = Path("reports/figures/sensitivity_mae_vs_horizon.png")
    plot_sensitivity_mae_vs_horizon(horizon_results, fig_path)

    # 4. Baseline window length sensitivity
    baseline_window_results = evaluate_baseline_window_sensitivity(df, windows=[3, 7, 14, 21])

    # 5. Update artifacts/metrics.json
    metrics_path = Path("artifacts/metrics.json")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    metrics["cross_conformal_jackknife_plus_comparison"] = conformal_comp
    metrics["progression_sensitivity_analysis"] = {
        "forecast_horizons": horizon_results,
        "baseline_window_lengths": baseline_window_results,
        "figure_artifact": str(fig_path),
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Updated {metrics_path} with Phase D uncertainty and sensitivity metrics.")


if __name__ == "__main__":
    main()
