"""Evaluation metrics, bootstrap confidence intervals, and uncertainty coverage utilities."""
from typing import Callable, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prefix: str = ""
) -> Dict[str, float]:
    """Compute comprehensive regression evaluation metrics."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    # Filter out NaNs if any exist
    valid_mask = (~np.isnan(y_true)) & (~np.isnan(y_pred))
    y_true_clean = y_true[valid_mask]
    y_pred_clean = y_pred[valid_mask]

    if len(y_true_clean) == 0:
        return {
            f"{prefix}mae": np.nan,
            f"{prefix}rmse": np.nan,
            f"{prefix}r2": np.nan,
            f"{prefix}spearman_rho": np.nan,
        }

    mae = float(mean_absolute_error(y_true_clean, y_pred_clean))
    rmse = float(np.sqrt(mean_squared_error(y_true_clean, y_pred_clean)))
    r2 = float(r2_score(y_true_clean, y_pred_clean))
    
    # Spearman rank correlation
    if np.var(y_pred_clean) > 1e-9 and np.var(y_true_clean) > 1e-9:
        rho, _ = stats.spearmanr(y_true_clean, y_pred_clean)
        rho = float(rho)
    else:
        rho = 0.0

    return {
        f"{prefix}mae": round(mae, 4),
        f"{prefix}rmse": round(rmse, 4),
        f"{prefix}r2": round(r2, 4),
        f"{prefix}spearman_rho": round(rho, 4),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    prefix: str = ""
) -> Dict[str, float]:
    """Compute comprehensive classification evaluation metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(int)

    # Sensitivity (True Positive Rate) and Specificity (True Negative Rate)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # AUROC & PR-AUC
    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auroc = 0.5

    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except Exception:
        pr_auc = 0.0

    brier = float(brier_score_loss(y_true, y_prob))
    accuracy = float((tp + tn) / max(1, len(y_true)))

    return {
        f"{prefix}auroc": round(auroc, 4),
        f"{prefix}pr_auc": round(pr_auc, 4),
        f"{prefix}sensitivity": round(sensitivity, 4),
        f"{prefix}specificity": round(specificity, 4),
        f"{prefix}brier_score": round(brier, 4),
        f"{prefix}accuracy": round(accuracy, 4),
    }


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_func: Callable[[np.ndarray, np.ndarray], float],
    n_bootstraps: int = 1000,
    confidence: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float]:
    """Compute percentile bootstrap confidence intervals.

    Returns (observed, ci_lower, ci_upper).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    valid_mask = (~np.isnan(y_true)) & (~np.isnan(y_pred))
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]

    n = len(y_true)
    if n == 0:
        return np.nan, np.nan, np.nan

    observed = float(metric_func(y_true, y_pred))
    rng = np.random.default_rng(seed)

    boot_scores = []
    for _ in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        sample_true = y_true[idx]
        sample_pred = y_pred[idx]
        try:
            score = metric_func(sample_true, sample_pred)
            boot_scores.append(score)
        except Exception:
            continue

    if not boot_scores:
        return observed, observed, observed

    alpha = (1.0 - confidence) / 2.0
    lower = float(np.percentile(boot_scores, 100 * alpha))
    upper = float(np.percentile(boot_scores, 100 * (1.0 - alpha)))
    return round(observed, 4), round(lower, 4), round(upper, 4)


def compute_interval_coverage(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray
) -> float:
    """Compute empirical coverage percentage for prediction intervals."""
    y_true = np.asarray(y_true)
    y_lower = np.asarray(y_lower)
    y_upper = np.asarray(y_upper)

    valid_mask = (~np.isnan(y_true)) & (~np.isnan(y_lower)) & (~np.isnan(y_upper))
    y_true = y_true[valid_mask]
    y_lower = y_lower[valid_mask]
    y_upper = y_upper[valid_mask]

    if len(y_true) == 0:
        return 0.0

    inside = (y_true >= y_lower) & (y_true <= y_upper)
    coverage = float(np.mean(inside))
    return round(coverage, 4)


def compute_per_subject_errors(
    df: pd.DataFrame,
    y_true_col: str,
    y_pred_col: str,
    subject_col: str = "subject#"
) -> pd.DataFrame:
    """Compute subject-level MAE and RMSE distributions."""
    subj_errors = []
    for subj, group in df.groupby(subject_col):
        yt = group[y_true_col].values
        yp = group[y_pred_col].values
        valid = (~np.isnan(yt)) & (~np.isnan(yp))
        if np.sum(valid) > 0:
            mae = float(mean_absolute_error(yt[valid], yp[valid]))
            rmse = float(np.sqrt(mean_squared_error(yt[valid], yp[valid])))
            subj_errors.append({
                "subject": subj,
                "n_samples": int(np.sum(valid)),
                "mae": round(mae, 4),
                "rmse": round(rmse, 4)
            })
    return pd.DataFrame(subj_errors)
