#!/usr/bin/env python3
"""Training and validation script for Longitudinal Motor Progression (Track A).

Executes:
1. Strictly causal time-aware feature engineering.
2. Subject-wise GroupKFold (n_splits=5) cross-validation.
3. Temporal forward-chaining validation (early-study train -> late-study test on held-out subjects).
4. All mandatory baselines (Mean, Persistence, Linear Extrapolation, Ridge, ElasticNet, LMM).
5. ML models (Random Forest, LightGBM with Optuna tuning).
6. Uncertainty intervals and empirical coverage via Quantile Gradient Boosting.
7. Feature ablation (Base voice vs Time-aware vs Time-aware + Covariates).
8. Exports results table with bootstrap 95% CIs to artifacts/metrics.json.
"""
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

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
    build_lightgbm_pipeline,
    build_random_forest_pipeline,
    save_progression_artifacts,
    tune_lightgbm_optuna,
)
from src.utils.config import load_config
from src.utils.logging import get_logger
from src.utils.metrics import (
    compute_bootstrap_ci,
    compute_interval_coverage,
    compute_per_subject_errors,
    compute_regression_metrics,
    mean_absolute_error,
    r2_score,
)

logger = get_logger("train_progression")


def run_subject_wise_cv(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "target_t1_nowcast",
    n_splits: int = 5,
    random_state: int = 42
) -> Dict[str, Any]:
    """Execute 5-fold Subject-Wise GroupKFold cross-validation across all models."""
    logger.info(f"Starting Subject-Wise GroupKFold (k={n_splits}) on target: {target_col}...")
    gkf = GroupKFold(n_splits=n_splits)

    X = df[feature_cols].values
    y = df[target_col].values
    groups = df["subject#"].values

    models = {
        "Mean_Baseline": MeanBaseline(),
        "Persistence_Baseline": PersistenceBaseline(),
        "Linear_Extrapolation": LinearExtrapolationBaseline(),
        "Ridge_CV": create_ridge_pipeline(cv_folds=3),
        "ElasticNet_CV": create_elasticnet_pipeline(cv_folds=3),
        "Linear_Mixed_Effects": LinearMixedEffectsBaseline(),
        "Random_Forest": build_random_forest_pipeline(n_estimators=100, max_depth=10, random_state=random_state),
        "LightGBM": build_lightgbm_pipeline(n_estimators=100, learning_rate=0.05, max_depth=6, random_state=random_state),
    }

    fold_predictions = {name: np.zeros(len(df), dtype=np.float64) for name in models}
    fold_metrics = {name: [] for name in models}

    # Store prediction intervals for Quantile LightGBM
    quantile_point = np.zeros(len(df), dtype=np.float64)
    quantile_lower = np.zeros(len(df), dtype=np.float64)
    quantile_upper = np.zeros(len(df), dtype=np.float64)

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()
        test_subjs = test_df["subject#"].unique()
        logger.info(f"  Fold {fold + 1}/{n_splits}: Train={len(train_df)}, Test={len(test_df)}, Test Subjs={len(test_subjs)}")

        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]

        # 1. Mean baseline
        mb = MeanBaseline().fit(X_tr, y_tr)
        preds_mb = mb.predict(X_te)
        fold_predictions["Mean_Baseline"][test_idx] = preds_mb
        fold_metrics["Mean_Baseline"].append(compute_regression_metrics(y_te, preds_mb))

        # 2. Persistence baseline (subject series prediction)
        pb = PersistenceBaseline(fallback_mean=float(np.mean(y_tr))).fit(X_tr, y_tr)
        preds_pb = np.zeros(len(test_df))
        offset = 0
        for subj, s_group in test_df.groupby("subject#", sort=False):
            s_preds = pb.predict_subject_series(s_group, target_col=target_col)
            preds_pb[offset : offset + len(s_preds)] = s_preds
            offset += len(s_preds)
        fold_predictions["Persistence_Baseline"][test_idx] = preds_pb
        fold_metrics["Persistence_Baseline"].append(compute_regression_metrics(y_te, preds_pb))

        # 3. Linear Extrapolation baseline
        le = LinearExtrapolationBaseline(fallback_mean=float(np.mean(y_tr))).fit(X_tr, y_tr)
        preds_le = np.zeros(len(test_df))
        offset = 0
        for subj, s_group in test_df.groupby("subject#", sort=False):
            s_preds = le.predict_subject_series(s_group, time_col="test_time", target_col=target_col)
            preds_le[offset : offset + len(s_preds)] = s_preds
            offset += len(s_preds)
        fold_predictions["Linear_Extrapolation"][test_idx] = preds_le
        fold_metrics["Linear_Extrapolation"].append(compute_regression_metrics(y_te, preds_le))

        # 4. Ridge CV
        ridge = create_ridge_pipeline(cv_folds=3).fit(X_tr, y_tr)
        preds_ridge = ridge.predict(X_te)
        fold_predictions["Ridge_CV"][test_idx] = preds_ridge
        fold_metrics["Ridge_CV"].append(compute_regression_metrics(y_te, preds_ridge))

        # 5. ElasticNet CV
        enet = create_elasticnet_pipeline(cv_folds=3).fit(X_tr, y_tr)
        preds_enet = enet.predict(X_te)
        fold_predictions["ElasticNet_CV"][test_idx] = preds_enet
        fold_metrics["ElasticNet_CV"].append(compute_regression_metrics(y_te, preds_enet))

        # 6. Linear Mixed-Effects Model
        lmm = LinearMixedEffectsBaseline().fit(train_df, target_col=target_col)
        preds_lmm = lmm.predict(test_df)
        fold_predictions["Linear_Mixed_Effects"][test_idx] = preds_lmm
        fold_metrics["Linear_Mixed_Effects"].append(compute_regression_metrics(y_te, preds_lmm))

        # 7. Random Forest
        rf = build_random_forest_pipeline(n_estimators=100, max_depth=10, random_state=random_state)
        rf.fit(X_tr, y_tr)
        preds_rf = rf.predict(X_te)
        fold_predictions["Random_Forest"][test_idx] = preds_rf
        fold_metrics["Random_Forest"].append(compute_regression_metrics(y_te, preds_rf))

        # 8. LightGBM
        lgbm = build_lightgbm_pipeline(n_estimators=100, learning_rate=0.05, max_depth=6, random_state=random_state)
        lgbm.fit(X_tr, y_tr)
        preds_lgbm = lgbm.predict(X_te)
        fold_predictions["LightGBM"][test_idx] = preds_lgbm
        fold_metrics["LightGBM"].append(compute_regression_metrics(y_te, preds_lgbm))

        # 9. Quantile Ensemble for Uncertainty Intervals
        qe = QuantileProgressionEnsemble(base_params={"n_estimators": 100, "max_depth": 6}, random_state=random_state)
        qe.fit(X_tr, y_tr)
        pt, low, high = qe.predict_intervals(X_te)
        quantile_point[test_idx] = pt
        quantile_lower[test_idx] = low
        quantile_upper[test_idx] = high

    # Summary metrics table
    summary_results = {}
    for name in models:
        oof_preds = fold_predictions[name]
        overall = compute_regression_metrics(y, oof_preds)

        # Compute bootstrap 95% CIs on overall OOF predictions
        mae_obs, mae_low, mae_high = compute_bootstrap_ci(y, oof_preds, mean_absolute_error, n_bootstraps=500, seed=random_state)
        r2_obs, r2_low, r2_high = compute_bootstrap_ci(y, oof_preds, r2_score, n_bootstraps=500, seed=random_state)

        # Average across folds
        f_maes = [m["mae"] for m in fold_metrics[name]]
        f_rmses = [m["rmse"] for m in fold_metrics[name]]
        f_r2s = [m["r2"] for m in fold_metrics[name]]
        f_rhos = [m["spearman_rho"] for m in fold_metrics[name]]

        summary_results[name] = {
            "mae_mean": round(float(np.mean(f_maes)), 4),
            "mae_std": round(float(np.std(f_maes)), 4),
            "rmse_mean": round(float(np.mean(f_rmses)), 4),
            "rmse_std": round(float(np.std(f_rmses)), 4),
            "r2_mean": round(float(np.mean(f_r2s)), 4),
            "r2_std": round(float(np.std(f_r2s)), 4),
            "spearman_rho_mean": round(float(np.mean(f_rhos)), 4),
            "spearman_rho_std": round(float(np.std(f_rhos)), 4),
            "oof_overall": overall,
            "bootstrap_ci_95": {
                "mae": [mae_low, mae_high],
                "r2": [r2_low, r2_high]
            }
        }

    # Uncertainty coverage
    coverage_90 = compute_interval_coverage(y, quantile_lower, quantile_upper)
    summary_results["Quantile_Uncertainty"] = {
        "nominal_confidence": 0.90,
        "empirical_coverage": coverage_90,
        "mean_interval_width": round(float(np.mean(quantile_upper - quantile_lower)), 4),
    }

    # Per-subject errors for best ML model (LightGBM)
    df_eval = df.copy()
    df_eval["pred_lightgbm"] = fold_predictions["LightGBM"]
    df_eval["y_true"] = y
    subj_errs = compute_per_subject_errors(df_eval, "y_true", "pred_lightgbm")

    return {
        "summary": summary_results,
        "fold_predictions": fold_predictions,
        "uncertainty": {
            "lower": quantile_lower,
            "upper": quantile_upper,
            "coverage": coverage_90
        },
        "per_subject_errors": subj_errs.to_dict(orient="records")
    }


def run_temporal_forward_chaining(
    df: pd.DataFrame,
    feature_cols: List[str],
    cutoff_day: float = 90.0,
    target_col: str = "target_t1_nowcast",
    random_state: int = 42
) -> Dict[str, Any]:
    """Temporal forward-chaining with held-out subjects.

    Train: records with test_time <= cutoff_day across 80% of subjects.
    Test: records with test_time > cutoff_day across remaining 20% of subjects.
    Rigorous test of both future time and unseen patient generalization.
    """
    logger.info(f"Running Temporal Forward-Chaining Validation (cutoff={cutoff_day} days)...")
    subjects = np.unique(df["subject#"].values)
    rng = np.random.default_rng(random_state)
    shuffled_subjs = rng.permutation(subjects)

    n_train_subjs = int(0.8 * len(shuffled_subjs))
    train_subjs = shuffled_subjs[:n_train_subjs]
    test_subjs = shuffled_subjs[n_train_subjs:]

    train_mask = (df["subject#"].isin(train_subjs)) & (df["test_time"] <= cutoff_day)
    test_mask = (df["subject#"].isin(test_subjs)) & (df["test_time"] > cutoff_day)

    train_df = df[train_mask]
    test_df = df[test_mask]

    logger.info(f"  Temporal Train: {len(train_df)} rows ({len(train_subjs)} subjects, t <= {cutoff_day}d)")
    logger.info(f"  Temporal Test:  {len(test_df)} rows ({len(test_subjs)} subjects, t > {cutoff_day}d)")

    X_tr = train_df[feature_cols].values
    y_tr = train_df[target_col].values
    X_te = test_df[feature_cols].values
    y_te = test_df[target_col].values

    # Train baselines and models
    results = {}

    # Mean
    mb = MeanBaseline().fit(X_tr, y_tr)
    results["Mean_Baseline"] = compute_regression_metrics(y_te, mb.predict(X_te))

    # Persistence
    pb = PersistenceBaseline(fallback_mean=float(np.mean(y_tr))).fit(X_tr, y_tr)
    preds_pb = np.zeros(len(test_df))
    offset = 0
    for subj, s_group in test_df.groupby("subject#", sort=False):
        preds_pb[offset : offset + len(s_group)] = pb.predict_subject_series(s_group, target_col=target_col)
        offset += len(s_group)
    results["Persistence_Baseline"] = compute_regression_metrics(y_te, preds_pb)

    # Ridge
    ridge = create_ridge_pipeline().fit(X_tr, y_tr)
    results["Ridge_CV"] = compute_regression_metrics(y_te, ridge.predict(X_te))

    # LMM
    lmm = LinearMixedEffectsBaseline().fit(train_df, target_col=target_col)
    results["Linear_Mixed_Effects"] = compute_regression_metrics(y_te, lmm.predict(test_df))

    # LightGBM
    lgb_model = build_lightgbm_pipeline(n_estimators=100, learning_rate=0.05, max_depth=6, random_state=random_state)
    lgb_model.fit(X_tr, y_tr)
    results["LightGBM"] = compute_regression_metrics(y_te, lgb_model.predict(X_te))

    # Random Forest
    rf = build_random_forest_pipeline(n_estimators=100, max_depth=10, random_state=random_state)
    rf.fit(X_tr, y_tr)
    results["Random_Forest"] = compute_regression_metrics(y_te, rf.predict(X_te))

    return results


def run_feature_ablation_experiment(
    df: pd.DataFrame,
    base_features: List[str],
    all_features: List[str],
    random_state: int = 42
) -> Dict[str, Any]:
    """Evaluate performance across 3 feature subsets."""
    logger.info("Running feature ablation experiments...")
    gkf = GroupKFold(n_splits=5)
    y = df["target_t1_nowcast"].values
    groups = df["subject#"].values

    subsets = {
        "A1_Base_Acoustic_Only (16 feats)": base_features,
        "A2_Time_Aware_No_Covariates": [f for f in all_features if f not in ["age", "sex"]],
        "A3_Time_Aware_With_Covariates": all_features,
    }

    ablation_results = {}
    for sub_name, feats in subsets.items():
        X = df[feats].values
        oof_preds = np.zeros(len(df))

        for train_idx, test_idx in gkf.split(X, y, groups=groups):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_te = X[test_idx]

            model = build_lightgbm_pipeline(n_estimators=100, max_depth=6, random_state=random_state)
            model.fit(X_tr, y_tr)
            oof_preds[test_idx] = model.predict(X_te)

        ablation_results[sub_name] = compute_regression_metrics(y, oof_preds)
        ablation_results[sub_name]["n_features"] = len(feats)

    return ablation_results


def run_target_t2_forecast_experiment(
    df: pd.DataFrame,
    feature_cols: List[str],
    random_state: int = 42
) -> Dict[str, Any]:
    """Train and evaluate 28-day forecast model (T2)."""
    logger.info("Evaluating Target T2: 28-day motor_UPDRS change forecast...")
    valid_mask = ~df["target_t2_forecast_delta"].isna()
    df_t2 = df[valid_mask].reset_index(drop=True)

    X = df_t2[feature_cols].values
    y = df_t2["target_t2_forecast_delta"].values
    groups = df_t2["subject#"].values

    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(df_t2))
    oof_mean_preds = np.zeros(len(df_t2))

    for train_idx, test_idx in gkf.split(X, y, groups=groups):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te = X[test_idx]

        model = build_lightgbm_pipeline(n_estimators=100, max_depth=5, random_state=random_state)
        model.fit(X_tr, y_tr)
        oof_preds[test_idx] = model.predict(X_te)
        oof_mean_preds[test_idx] = np.mean(y_tr)

    return {
        "n_samples": len(df_t2),
        "mean_baseline": compute_regression_metrics(y, oof_mean_preds),
        "lightgbm_forecast": compute_regression_metrics(y, oof_preds),
        "target_std": round(float(np.std(y)), 4),
        "target_mean": round(float(np.mean(y)), 4)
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

    # Identify feature columns
    target_cols = [
        "target_t1_nowcast", "target_t2_forecast_delta", "target_t3_progression_class",
        "motor_UPDRS", "total_UPDRS"
    ]
    meta_cols = ["subject#", "test_time"]
    feature_cols = [c for c in df_feat.columns if c not in target_cols and c not in meta_cols]
    base_features = config["features"]["base_voice_features"]

    logger.info(f"Feature set size: {len(feature_cols)} engineered features.")

    # 2. Subject-Wise Cross-Validation
    cv_results = run_subject_wise_cv(
        df_feat,
        feature_cols=feature_cols,
        target_col="target_t1_nowcast",
        n_splits=config["validation"]["subject_k_folds"],
        random_state=config["project"]["random_seed"]
    )

    # 3. Temporal Forward-Chaining
    temporal_results = run_temporal_forward_chaining(
        df_feat,
        feature_cols=feature_cols,
        cutoff_day=90.0,
        target_col="target_t1_nowcast",
        random_state=config["project"]["random_seed"]
    )

    # 4. Feature Ablation
    ablation_results = run_feature_ablation_experiment(
        df_feat,
        base_features=base_features,
        all_features=feature_cols,
        random_state=config["project"]["random_seed"]
    )

    # 5. Target T2 Forecast Experiment
    t2_results = run_target_t2_forecast_experiment(
        df_feat,
        feature_cols=feature_cols,
        random_state=config["project"]["random_seed"]
    )

    # 6. Fit Final Progression Model on Full Dataset and Save
    logger.info("Training final production Quantile Progression Ensemble...")
    X_full = df_feat[feature_cols].values
    y_full = df_feat["target_t1_nowcast"].values
    final_model = QuantileProgressionEnsemble(
        base_params={"n_estimators": 150, "max_depth": 7, "learning_rate": 0.05},
        random_state=config["project"]["random_seed"]
    )
    final_model.fit(X_full, y_full)
    save_progression_artifacts(final_model, feature_cols, artifacts_dir, version=config["project"]["version"])

    # 7. Compile Final Metrics JSON
    metrics_payload = {
        "metadata": {
            "project": config["project"]["name"],
            "version": config["project"]["version"],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_records": len(df_feat),
            "n_subjects": int(df_feat["subject#"].nunique()),
            "n_features": len(feature_cols),
            "random_seed": config["project"]["random_seed"],
            "disclaimer": config["project"]["disclaimer"]
        },
        "subject_wise_cv": cv_results["summary"],
        "temporal_forward_chaining": temporal_results,
        "feature_ablation": ablation_results,
        "t2_forecast_28d": t2_results,
        "uncertainty": cv_results["summary"]["Quantile_Uncertainty"],
        "per_subject_errors": cv_results["per_subject_errors"]
    }

    metrics_path = artifacts_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    logger.info(f"Saved complete metrics payload to {metrics_path}")

    elapsed = time.time() - start_time
    logger.info(f"Progression modeling pipeline finished in {elapsed:.1f}s.")

    # Print summary results table
    print("\n" + "=" * 80)
    print("SUBJECT-WISE 5-FOLD CV PROGRESSION BENCHMARK (Track A: Nowcast motor_UPDRS)")
    print("=" * 80)
    print(f"{'Model / Baseline':<28} | {'MAE (Mean±SD)':<16} | {'RMSE (Mean±SD)':<16} | {'R²':<8} | {'Spearman ρ':<10}")
    print("-" * 80)
    for model_name, stats in cv_results["summary"].items():
        if model_name == "Quantile_Uncertainty":
            continue
        mae_str = f"{stats['mae_mean']:.3f} ± {stats['mae_std']:.3f}"
        rmse_str = f"{stats['rmse_mean']:.3f} ± {stats['rmse_std']:.3f}"
        r2_str = f"{stats['r2_mean']:.3f}"
        rho_str = f"{stats['spearman_rho_mean']:.3f}"
        print(f"{model_name:<28} | {mae_str:<16} | {rmse_str:<16} | {r2_str:<8} | {rho_str:<10}")
    print("=" * 80)
    print(f"90% Prediction Interval Empirical Coverage: {cv_results['summary']['Quantile_Uncertainty']['empirical_coverage']*100:.1f}%\n")


if __name__ == "__main__":
    main()
