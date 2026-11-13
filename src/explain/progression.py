"""Time-aware explainability and SHAP attribution for Parkinson's progression (Track A)."""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import shap
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

from src.utils.logging import get_logger

logger = get_logger("explain.progression")


def compute_shap_values(
    model: Any,
    X: np.ndarray,
    feature_names: List[str]
) -> Tuple[shap.TreeExplainer, np.ndarray, shap.Explanation]:
    """Calculate SHAP values for the progression model."""
    # Scale features using the fitted scaler in model
    X_scaled = model.scaler.transform(X)
    explainer = shap.TreeExplainer(model.point_model)
    shap_values = explainer.shap_values(X_scaled)
    explanation = explainer(X_scaled)
    explanation.feature_names = feature_names
    return explainer, shap_values, explanation


def aggregate_shap_by_base_biomarker(
    shap_values: np.ndarray,
    feature_names: List[str],
    base_biomarkers: List[str]
) -> pd.Series:
    """Sum mean absolute SHAP attributions across all temporal manifestations of each vocal biomarker."""
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    feat_shap_dict = dict(zip(feature_names, mean_abs_shap))

    aggregated = {}
    for base in base_biomarkers:
        # Match base name as prefix or substring
        matched_feats = [f for f in feature_names if f == base or f.startswith(f"{base}_")]
        total_importance = sum(feat_shap_dict.get(f, 0.0) for f in matched_feats)
        aggregated[base] = total_importance

    return pd.Series(aggregated).sort_values(ascending=False)


def aggregate_shap_by_temporal_pattern(
    shap_values: np.ndarray,
    feature_names: List[str]
) -> pd.Series:
    """Aggregate mean absolute SHAP values by temporal feature representation type."""
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    feat_shap_dict = dict(zip(feature_names, mean_abs_shap))

    categories = {
        "Baseline Delta (Δ from Week 1)": 0.0,
        "Cumulative Trend (OLS Slope so far)": 0.0,
        "Rolling Statistics (7d & 14d)": 0.0,
        "Lagged History (Lag-1 & Lag-2)": 0.0,
        "Demographic Covariates (Age, Sex)": 0.0,
        "Study Elapsed Time (Days from baseline)": 0.0,
        "Raw Phonations (Current visit)": 0.0,
    }

    for feat, imp in feat_shap_dict.items():
        if "delta_base" in feat:
            categories["Baseline Delta (Δ from Week 1)"] += imp
        elif "slope_sofar" in feat:
            categories["Cumulative Trend (OLS Slope so far)"] += imp
        elif "roll" in feat:
            categories["Rolling Statistics (7d & 14d)"] += imp
        elif "lag" in feat:
            categories["Lagged History (Lag-1 & Lag-2)"] += imp
        elif feat in ["age", "sex"]:
            categories["Demographic Covariates (Age, Sex)"] += imp
        elif feat == "days_since_baseline":
            categories["Study Elapsed Time (Days from baseline)"] += imp
        else:
            categories["Raw Phonations (Current visit)"] += imp

    return pd.Series(categories).sort_values(ascending=False)


def compute_shap_rank_stability(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_names: List[str],
    n_splits: int = 5,
    random_state: int = 42
) -> Dict[str, Any]:
    """Evaluate SHAP ranking stability across Subject-Wise CV folds.

    Computes pairwise Spearman and Kendall rank correlations of feature importances.
    """
    import lightgbm as lgb
    from sklearn.preprocessing import StandardScaler

    gkf = GroupKFold(n_splits=n_splits)
    fold_importances = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te = X[test_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        m = lgb.LGBMRegressor(n_estimators=80, max_depth=5, learning_rate=0.05, random_state=random_state, verbose=-1)
        m.fit(X_tr_s, y_tr)

        # TreeExplainer on validation split (or subsample for speed)
        sub_te = X_te_s if len(X_te_s) <= 250 else X_te_s[:250]
        explainer = shap.TreeExplainer(m)
        sv = explainer.shap_values(sub_te)
        fold_importances.append(np.mean(np.abs(sv), axis=0))

    # Compute pairwise Spearman and Kendall rank correlations between folds
    n_folds = len(fold_importances)
    spearman_corrs = []
    kendall_corrs = []

    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            rho, _ = stats.spearmanr(fold_importances[i], fold_importances[j])
            tau, _ = stats.kendalltau(fold_importances[i], fold_importances[j])
            if not np.isnan(rho):
                spearman_corrs.append(rho)
            if not np.isnan(tau):
                kendall_corrs.append(tau)

    return {
        "mean_spearman_rho": round(float(np.mean(spearman_corrs)), 4),
        "std_spearman_rho": round(float(np.std(spearman_corrs)), 4),
        "mean_kendall_tau": round(float(np.mean(kendall_corrs)), 4),
        "std_kendall_tau": round(float(np.std(kendall_corrs)), 4),
        "n_fold_comparisons": len(spearman_corrs)
    }


def compute_permutation_importance_summary(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 5,
    random_state: int = 42
) -> pd.Series:
    """Compute permutation importance on scaled data."""
    X_s = model.scaler.transform(X)
    res = permutation_importance(
        model.point_model,
        X_s,
        y,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1
    )
    return pd.Series(res.importances_mean, index=feature_names).sort_values(ascending=False)
