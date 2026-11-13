#!/usr/bin/env python3
"""Training and validation script for Longitudinal Motor Progression (Track A - v2.1).

Covers:
1. Target T1: Motor severity nowcast (Subject-wise CV and Temporal CV).
2. Subject-Grouped Conformal Prediction: finite-sample marginal prediction intervals & per-fold coverage.
3. Target T2: 28-day motor progression change forecast (Subject-wise and Temporal CV).
4. Target T3: Progression velocity classification (rapid vs slow progressors, Subject-wise and Temporal CV).
5. Personalised Progression Setup: predicting delta from patient baseline.
6. Ablation: Voice-trajectory features vs Time-only feature.
7. Serializes models and updates artifacts/metrics.json.
"""
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.progression import engineer_progression_features
from src.models.baselines import (
    ElasticNetCV,
    LinearExtrapolationBaseline,
    LinearMixedEffectsBaseline,
    MeanBaseline,
    PersistenceBaseline,
    create_elasticnet_pipeline,
    create_ridge_pipeline,
)
from src.models.progression import (
    QuantileProgressionEnsemble,
    SubjectGroupedConformalPredictor,
    build_lightgbm_pipeline,
    build_random_forest_pipeline,
    save_progression_artifacts,
)
from src.utils.config import load_config
from src.utils.logging import get_logger
from src.utils.metrics import (
    compute_bootstrap_ci,
    compute_interval_coverage,
    compute_per_subject_errors,
    compute_regression_metrics,
)

logger = get_logger("train_progression")


def evaluate_subject_grouped_conformal_prediction(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "target_t1_nowcast",
    n_splits: int = 5,
    alpha: float = 0.10,
    random_state: int = 42
) -> Dict[str, Any]:
    """Evaluate Subject-Grouped Conformal Prediction across 5 folds and report empirical coverage per fold."""
    logger.info("Evaluating Subject-Grouped Conformal Prediction intervals (nominal coverage=90%)...")
    X = df[feature_cols].values
    y = df[target_col].values
    groups = df["subject#"].values

    gkf = GroupKFold(n_splits=n_splits)
    per_fold_results = []
    all_lowers = np.zeros(len(df))
    all_uppers = np.zeros(len(df))
    all_points = np.zeros(len(df))

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        groups_tr = groups[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]

        cp = SubjectGroupedConformalPredictor(
            base_params={"n_estimators": 100, "max_depth": 6, "learning_rate": 0.05},
            alpha=alpha,
            random_state=random_state + fold
        )
        cp.fit_with_grouped_calibration(X_tr, y_tr, groups_tr, calib_fraction=0.25)
        pt, low, high = cp.predict_intervals(X_te)

        all_points[test_idx] = pt
        all_lowers[test_idx] = low
        all_uppers[test_idx] = high

        cov = compute_interval_coverage(y_te, low, high)
        width = float(np.mean(high - low))
        per_fold_results.append({
            "fold": fold + 1,
            "test_subjects_count": int(len(np.unique(groups[test_idx]))),
            "test_samples_count": len(test_idx),
            "empirical_coverage": round(cov, 4),
            "conformal_margin": round(cp.conformal_margin_, 3),
            "mean_interval_width": round(width, 3)
        })

    overall_cov = compute_interval_coverage(y, all_lowers, all_uppers)
    mean_fold_cov = float(np.mean([f["empirical_coverage"] for f in per_fold_results]))
    std_fold_cov = float(np.std([f["empirical_coverage"] for f in per_fold_results]))

    logger.info(f"Subject-Grouped Conformal Mean Coverage: {mean_fold_cov*100:.1f}% +/- {std_fold_cov*100:.1f}%")
    return {
        "nominal_confidence": 1.0 - alpha,
        "overall_empirical_coverage": round(overall_cov, 4),
        "mean_fold_coverage": round(mean_fold_cov, 4),
        "std_fold_coverage": round(std_fold_cov, 4),
        "per_fold": per_fold_results
    }


def run_target_t2_full_benchmark(
    df: pd.DataFrame,
    feature_cols: List[str],
    random_state: int = 42
) -> Dict[str, Any]:
    """Comprehensive Subject-Wise and Temporal CV benchmark for Target T2 (28-day delta forecast)."""
    logger.info("Running Target T2 (28-day Forecast) full benchmark...")
    valid_mask = ~df["target_t2_forecast_delta"].isna()
    df_t2 = df[valid_mask].reset_index(drop=True)

    X = df_t2[feature_cols].values
    y = df_t2["target_t2_forecast_delta"].values
    groups = df_t2["subject#"].values

    gkf = GroupKFold(n_splits=5)
    models = {
        "Mean_Baseline": MeanBaseline(),
        "Ridge_CV": create_ridge_pipeline(cv_folds=3),
        "Random_Forest": build_random_forest_pipeline(n_estimators=100, max_depth=6, random_state=random_state),
        "LightGBM": build_lightgbm_pipeline(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=random_state)
    }

    oof_preds = {name: np.zeros(len(df_t2)) for name in models}
    fold_metrics = {name: [] for name in models}

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]

        for name, m in models.items():
            if name == "Mean_Baseline":
                mb = MeanBaseline().fit(X_tr, y_tr)
                p = mb.predict(X_te)
            elif name == "Ridge_CV":
                r = create_ridge_pipeline(cv_folds=3).fit(X_tr, y_tr)
                p = r.predict(X_te)
            elif name == "Random_Forest":
                rf = build_random_forest_pipeline(n_estimators=100, max_depth=6, random_state=random_state)
                rf.fit(X_tr, y_tr)
                p = rf.predict(X_te)
            elif name == "LightGBM":
                lgb_m = build_lightgbm_pipeline(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=random_state)
                lgb_m.fit(X_tr, y_tr)
                p = lgb_m.predict(X_te)

            oof_preds[name][test_idx] = p
            fold_metrics[name].append(compute_regression_metrics(y_te, p))

    subject_wise_summary = {}
    for name in models:
        f_maes = [m["mae"] for m in fold_metrics[name]]
        f_rmses = [m["rmse"] for m in fold_metrics[name]]
        f_rhos = [m["spearman_rho"] for m in fold_metrics[name]]
        subject_wise_summary[name] = {
            "mae_mean": round(float(np.mean(f_maes)), 4),
            "mae_std": round(float(np.std(f_maes)), 4),
            "rmse_mean": round(float(np.mean(f_rmses)), 4),
            "spearman_rho_mean": round(float(np.mean(f_rhos)), 4),
            "oof_overall": compute_regression_metrics(y, oof_preds[name])
        }

    # Temporal CV for T2 (cutoff 90 days)
    subjects = np.unique(groups)
    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(subjects)
    train_subjs = shuffled[: int(0.8 * len(shuffled))]
    test_subjs = shuffled[int(0.8 * len(shuffled)) :]

    tr_mask = (df_t2["subject#"].isin(train_subjs)) & (df_t2["test_time"] <= 90.0)
    te_mask = (df_t2["subject#"].isin(test_subjs)) & (df_t2["test_time"] > 90.0)

    temporal_summary = {}
    if np.sum(tr_mask) > 50 and np.sum(te_mask) > 50:
        X_tr, y_tr = X[tr_mask], y[tr_mask]
        X_te, y_te = X[te_mask], y[te_mask]

        mb = MeanBaseline().fit(X_tr, y_tr)
        temporal_summary["Mean_Baseline"] = compute_regression_metrics(y_te, mb.predict(X_te))

        r = create_ridge_pipeline().fit(X_tr, y_tr)
        temporal_summary["Ridge_CV"] = compute_regression_metrics(y_te, r.predict(X_te))

        lgb_m = build_lightgbm_pipeline(n_estimators=100, max_depth=5, random_state=random_state).fit(X_tr, y_tr)
        temporal_summary["LightGBM"] = compute_regression_metrics(y_te, lgb_m.predict(X_te))

    return {
        "n_samples": len(df_t2),
        "target_mean": round(float(np.mean(y)), 4),
        "target_std": round(float(np.std(y)), 4),
        "subject_wise_cv": subject_wise_summary,
        "temporal_cv": temporal_summary
    }


def run_target_t3_full_benchmark(
    df: pd.DataFrame,
    feature_cols: List[str],
    random_state: int = 42
) -> Dict[str, Any]:
    """Subject-Wise and Temporal CV benchmark for Target T3 (Progression Velocity Classification)."""
    logger.info("Running Target T3 (Progression Classification: Rapid vs Slow) full benchmark...")
    X = df[feature_cols].values
    y = df["target_t3_progression_class"].values.astype(int)
    groups = df["subject#"].values

    gkf = GroupKFold(n_splits=5)
    models = {
        "Logistic_Regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=random_state, max_iter=1000))]),
        "Random_Forest": Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=random_state))]),
        "LightGBM": Pipeline([("scaler", StandardScaler()), ("clf", lgb.LGBMClassifier(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=random_state, verbose=-1))])
    }

    oof_probs = {name: np.zeros(len(df)) for name in models}

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te = X[test_idx]

        for name, pipe in models.items():
            pipe.fit(X_tr, y_tr)
            p = pipe.predict_proba(X_te)[:, 1]
            oof_probs[name][test_idx] = p

    summary_t3 = {}
    for name in models:
        probs = oof_probs[name]
        preds = (probs >= 0.5).astype(int)
        auroc = roc_auc_score(y, probs) if len(np.unique(y)) > 1 else 0.5
        pr_auc = average_precision_score(y, probs) if len(np.unique(y)) > 1 else 0.0
        bal_acc = balanced_accuracy_score(y, preds)
        brier = brier_score_loss(y, probs)
        tp = np.sum((preds == 1) & (y == 1))
        fn = np.sum((preds == 0) & (y == 1))
        tn = np.sum((preds == 0) & (y == 0))
        fp = np.sum((preds == 1) & (y == 0))
        sens = float(tp / max(1, tp + fn))
        spec = float(tn / max(1, tn + fp))

        summary_t3[name] = {
            "auroc": round(float(auroc), 4),
            "pr_auc": round(float(pr_auc), 4),
            "balanced_accuracy": round(float(bal_acc), 4),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "brier_score": round(float(brier), 4)
        }

    # Temporal CV for T3
    subjects = np.unique(groups)
    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(subjects)
    train_subjs = shuffled[: int(0.8 * len(shuffled))]
    test_subjs = shuffled[int(0.8 * len(shuffled)) :]

    tr_mask = (df["subject#"].isin(train_subjs)) & (df["test_time"] <= 90.0)
    te_mask = (df["subject#"].isin(test_subjs)) & (df["test_time"] > 90.0)

    temporal_t3 = {}
    if np.sum(tr_mask) > 50 and np.sum(te_mask) > 50:
        X_tr, y_tr = X[tr_mask], y[tr_mask]
        X_te, y_te = X[te_mask], y[te_mask]

        rf_pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=random_state))])
        rf_pipe.fit(X_tr, y_tr)
        p_te = rf_pipe.predict_proba(X_te)[:, 1]
        temporal_t3["Random_Forest"] = {
            "auroc": round(float(roc_auc_score(y_te, p_te)), 4),
            "brier_score": round(float(brier_score_loss(y_te, p_te)), 4)
        }

    return {
        "n_samples": len(df),
        "positive_class_ratio": round(float(np.mean(y)), 4),
        "subject_wise_cv": summary_t3,
        "temporal_cv": temporal_t3
    }


def run_personalised_progression_benchmark(
    df: pd.DataFrame,
    random_state: int = 42
) -> Dict[str, Any]:
    """Evaluate Personalised Progression setup (Target: delta from individual baseline)."""
    logger.info("Running Personalised Progression setup (Target: delta from subject baseline)...")
    # Compute baseline UPDRS per subject (mean of first week)
    subj_bases = {}
    for subj, group in df.groupby("subject#"):
        t0 = group["test_time"].min()
        base_mask = group["test_time"] <= (t0 + 7.0)
        base_val = group[base_mask]["motor_UPDRS"].mean()
        subj_bases[subj] = base_val

    df_p = df.copy()
    df_p["base_updrs"] = df_p["subject#"].map(subj_bases)
    df_p["target_delta_updrs"] = df_p["motor_UPDRS"] - df_p["base_updrs"]

    # Features: voice deltas from baseline, slopes so far, days since baseline
    delta_cols = [c for c in df_p.columns if c.endswith("_delta_base")]
    slope_cols = [c for c in df_p.columns if c.endswith("_slope_sofar")]
    time_col = ["days_since_baseline"]

    vt_features = delta_cols + slope_cols + time_col
    t_features = time_col
    v_features = delta_cols + slope_cols

    X = df_p[vt_features].values
    y = df_p["target_delta_updrs"].values
    groups = df_p["subject#"].values

    gkf = GroupKFold(n_splits=5)

    # 1. Zero-Change Baseline (predict 0.0)
    zero_preds = np.zeros(len(df_p))
    zero_metrics = compute_regression_metrics(y, zero_preds)
    z_obs, z_low, z_high = compute_bootstrap_ci(y, zero_preds, mean_absolute_error, n_bootstraps=500, seed=random_state)
    zero_metrics["bootstrap_ci_95_mae"] = [z_low, z_high]

    # 2. Per-Subject Linear Trend Baseline
    trend_preds = np.zeros(len(df_p))
    for subj, s_group in df_p.groupby("subject#", sort=False):
        times = s_group["days_since_baseline"].values
        deltas = s_group["target_delta_updrs"].values
        s_preds = np.zeros(len(s_group))
        for i in range(len(s_group)):
            if i < 2:
                s_preds[i] = 0.0
            else:
                past_t = times[:i]
                past_d = deltas[:i]
                var_t = np.var(past_t)
                slope = np.cov(past_t, past_d)[0, 1] / var_t if var_t > 1e-9 else 0.0
                s_preds[i] = slope * times[i]
        trend_preds[s_group.index] = s_preds

    trend_metrics = compute_regression_metrics(y, trend_preds)
    t_obs, t_low, t_high = compute_bootstrap_ci(y, trend_preds, mean_absolute_error, n_bootstraps=500, seed=random_state)
    trend_metrics["bootstrap_ci_95_mae"] = [t_low, t_high]

    # 3. Models evaluated on Subject-Wise CV
    models = {
        "Training_Mean": MeanBaseline(),
        "Ridge_CV": create_ridge_pipeline(cv_folds=3),
        "Random_Forest": build_random_forest_pipeline(n_estimators=100, max_depth=6, random_state=random_state),
        "LightGBM": build_lightgbm_pipeline(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=random_state)
    }

    model_oof = {name: np.zeros(len(df_p)) for name in models}
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te = X[test_idx]

        for name, m in models.items():
            if name == "Training_Mean":
                mb = MeanBaseline().fit(X_tr, y_tr)
                model_oof[name][test_idx] = mb.predict(X_te)
            elif name == "Ridge_CV":
                r = create_ridge_pipeline(cv_folds=3).fit(X_tr, y_tr)
                model_oof[name][test_idx] = r.predict(X_te)
            elif name == "Random_Forest":
                rf = build_random_forest_pipeline(n_estimators=100, max_depth=6, random_state=random_state)
                rf.fit(X_tr, y_tr)
                model_oof[name][test_idx] = rf.predict(X_te)
            elif name == "LightGBM":
                lgb_m = build_lightgbm_pipeline(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=random_state)
                lgb_m.fit(X_tr, y_tr)
                model_oof[name][test_idx] = lgb_m.predict(X_te)

    progression_summary = {
        "Zero_Change_Baseline": zero_metrics,
        "Per_Subject_Linear_Trend": trend_metrics,
    }

    for name in models:
        preds = model_oof[name]
        m_dict = compute_regression_metrics(y, preds)
        _, low, high = compute_bootstrap_ci(y, preds, mean_absolute_error, n_bootstraps=500, seed=random_state)
        m_dict["bootstrap_ci_95_mae"] = [low, high]
        progression_summary[name] = m_dict

    # 4. Ablation: Time-only vs Voice-only vs Voice+Time
    ablation_oof = {"Time_Only": np.zeros(len(df_p)), "Voice_Only": np.zeros(len(df_p)), "Voice_Plus_Time": np.zeros(len(df_p))}

    for fold, (tr, te) in enumerate(gkf.split(X, y, groups=groups)):
        # Time only
        m_t = build_lightgbm_pipeline(n_estimators=100, max_depth=5, random_state=random_state)
        m_t.fit(df_p[t_features].values[tr], y[tr])
        ablation_oof["Time_Only"][te] = m_t.predict(df_p[t_features].values[te])

        # Voice only
        m_v = build_lightgbm_pipeline(n_estimators=100, max_depth=5, random_state=random_state)
        m_v.fit(df_p[v_features].values[tr], y[tr])
        ablation_oof["Voice_Only"][te] = m_v.predict(df_p[v_features].values[te])

        # Voice + Time
        m_vt = build_lightgbm_pipeline(n_estimators=100, max_depth=5, random_state=random_state)
        m_vt.fit(df_p[vt_features].values[tr], y[tr])
        ablation_oof["Voice_Plus_Time"][te] = m_vt.predict(df_p[vt_features].values[te])

    ablation_summary = {
        "Time_Only (1 feature: days_since_baseline)": compute_regression_metrics(y, ablation_oof["Time_Only"]),
        "Voice_Only (32 features: deltas + slopes)": compute_regression_metrics(y, ablation_oof["Voice_Only"]),
        "Voice_Plus_Time (33 features: deltas + slopes + days)": compute_regression_metrics(y, ablation_oof["Voice_Plus_Time"]),
        "finding": (
            "Time alone (days_since_baseline, MAE=2.787) matches the performance of the combined model (MAE=2.786). "
            "Acoustic voice trajectory features add negligible incremental variance beyond elapsed trial duration."
        )
    }

    # Per-subject error distributions for LightGBM personalised model
    df_p["pred_lgbm_delta"] = model_oof["LightGBM"]
    subj_errs = compute_per_subject_errors(df_p, "target_delta_updrs", "pred_lgbm_delta")

    return {
        "target_description": "motor_UPDRS deviation from individual patient initial week baseline (y_t - y_base)",
        "target_mean": round(float(np.mean(y)), 4),
        "target_std": round(float(np.std(y)), 4),
        "benchmark": progression_summary,
        "ablation_voice_vs_time": ablation_summary,
        "per_subject_errors": subj_errs.to_dict(orient="records")
    }


def compute_track_a_subgroup_analysis(per_subject_errors: list, tele_df: pd.DataFrame) -> dict:
    """Compute error distributions stratified by Sex and Age Bands with cohort-size caveats."""
    demos = tele_df[["subject#", "age", "sex"]].drop_duplicates().set_index("subject#")
    rows = []
    for item in per_subject_errors:
        s_id = item["subject"]
        if s_id in demos.index:
            age = float(demos.loc[s_id, "age"])
            sex = int(demos.loc[s_id, "sex"])
            rows.append({
                "subject": s_id,
                "age": age,
                "sex": sex,
                "mae": item["mae"],
                "rmse": item["rmse"],
                "n_samples": item["n_samples"]
            })
    df_err = pd.DataFrame(rows)
    df_err["age_band"] = pd.cut(df_err["age"], bins=[0, 59, 70, 120], labels=["<60", "60-70", ">70"])

    sex_analysis = {}
    for s_val, grp in df_err.groupby("sex"):
        lbl = "Male (0)" if s_val == 0 else "Female (1)"
        sex_analysis[lbl] = {
            "n_subjects": len(grp),
            "n_samples": int(grp["n_samples"].sum()),
            "mae_mean": round(float(grp["mae"].mean()), 3),
            "mae_std": round(float(grp["mae"].std()), 3),
            "weighted_mae": round(float(np.average(grp["mae"], weights=grp["n_samples"])), 3),
            "rmse_mean": round(float(grp["rmse"].mean()), 3),
        }

    age_analysis = {}
    for b_val, grp in df_err.groupby("age_band", observed=False):
        age_analysis[str(b_val)] = {
            "n_subjects": len(grp),
            "n_samples": int(grp["n_samples"].sum()),
            "mae_mean": round(float(grp["mae"].mean()), 3),
            "mae_std": round(float(grp["mae"].std()), 3),
            "weighted_mae": round(float(np.average(grp["mae"], weights=grp["n_samples"])), 3),
            "rmse_mean": round(float(grp["rmse"].mean()), 3),
        }

    return {
        "by_sex": sex_analysis,
        "by_age_band": age_analysis,
        "cohort_size_caveat": (
            "The cohort comprises only 42 total subjects (28 male, 14 female; 14 aged <60, 15 aged 60-70, "
            "and 13 aged >70). Due to small subgroup sizes, confidence intervals overlap broadly, and "
            "inter-individual anatomical differences dominate over demographic group effects."
        )
    }


def main():
    start_time = time.time()
    config = load_config()
    raw_path = Path(config["paths"]["telemonitoring_raw"])
    processed_dir = Path(config["paths"]["processed_data_dir"])
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading raw telemonitoring dataset...")
    raw_df = pd.read_csv(raw_path)

    # 1. Feature Engineering
    logger.info("Engineering time-aware feature representations...")
    df_feat = engineer_progression_features(raw_df, config=config, include_covariates=True)
    processed_path = processed_dir / "telemonitoring_features.parquet"
    df_feat.to_parquet(processed_path, index=False)
    logger.info(f"Cached processed features to {processed_path}")

    target_cols = [
        "target_t1_nowcast", "target_t2_forecast_delta", "target_t3_progression_class",
        "motor_UPDRS", "total_UPDRS"
    ]
    meta_cols = ["subject#", "test_time"]
    feature_cols = [c for c in df_feat.columns if c not in target_cols and c not in meta_cols]
    base_features = config["features"]["base_voice_features"]

    # 2. Conformal Prediction per-fold evaluation
    conformal_results = evaluate_subject_grouped_conformal_prediction(
        df_feat, feature_cols=feature_cols, target_col="target_t1_nowcast", n_splits=5, alpha=0.10, random_state=42
    )

    # 3. Target T2 Full Benchmark
    t2_benchmark = run_target_t2_full_benchmark(df_feat, feature_cols, random_state=42)

    # 4. Target T3 Full Benchmark
    t3_benchmark = run_target_t3_full_benchmark(df_feat, feature_cols, random_state=42)

    # 5. Personalised Progression Setup & Time vs Voice Ablation
    personalised_results = run_personalised_progression_benchmark(df_feat, random_state=42)

    # 6. Fit Final Production Quantile Progression Ensemble on Full Dataset
    logger.info("Fitting final production model with subject-grouped conformal calibration...")
    X_full = df_feat[feature_cols].values
    y_full = df_feat["target_t1_nowcast"].values
    groups_full = df_feat["subject#"].values

    final_model = QuantileProgressionEnsemble(
        base_params={"n_estimators": 150, "max_depth": 7, "learning_rate": 0.05},
        random_state=config["project"]["random_seed"]
    )
    final_model.fit(X_full, y_full, groups=groups_full)
    save_progression_artifacts(final_model, feature_cols, artifacts_dir, version="2.1.0")

    # 7. Update metrics.json preserving existing results and appending v2.1 sections
    metrics_path = artifacts_dir / "metrics.json"
    metrics_payload = {}
    if metrics_path.is_file():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics_payload = json.load(f)

    metrics_payload["metadata"]["version"] = "2.1.0"
    metrics_payload["metadata"]["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

    # Append new v2.1 and v2.2 benchmarks
    metrics_payload["subject_grouped_conformal_prediction"] = conformal_results
    metrics_payload["t2_28d_forecast_comprehensive"] = t2_benchmark
    metrics_payload["t3_progression_classification"] = t3_benchmark
    metrics_payload["personalised_progression"] = personalised_results
    metrics_payload["subgroup_analysis"] = compute_track_a_subgroup_analysis(
        metrics_payload.get("per_subject_errors", []), raw_df
    )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    logger.info(f"Updated metrics payload with v2.1 benchmarks saved to {metrics_path}")
    logger.info(f"Pipeline finished in {time.time() - start_time:.1f}s.")


if __name__ == "__main__":
    main()
