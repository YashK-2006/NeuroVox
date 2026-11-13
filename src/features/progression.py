"""Time-aware feature engineering for Parkinson's motor progression (Track A).

Strictly causal: guarantees that for any observation at time t, all computed features
depend exclusively on data recorded at or before time t for that subject.
Zero future leakage.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger("features.progression")


def compute_causal_lags(
    group: pd.DataFrame,
    feature_cols: List[str],
    lags: List[int] = [1, 2]
) -> pd.DataFrame:
    """Compute lag-k values per subject.

    For initial observations where lag-k is not available, backfills with the earliest
    available observation up to that point (i.e. lag-1 at t=0 is observation t=0).
    """
    lag_dfs = []
    for k in lags:
        lagged = group[feature_cols].shift(k)
        # Causal backfill: fill initial NaN lags with the current value to avoid NaNs
        lagged = lagged.bfill()
        lagged.columns = [f"{col}_lag{k}" for col in feature_cols]
        lag_dfs.append(lagged)
    return pd.concat(lag_dfs, axis=1)


def compute_causal_rolling_stats(
    group: pd.DataFrame,
    feature_cols: List[str],
    windows_days: List[int] = [7, 14]
) -> pd.DataFrame:
    """Compute rolling mean and standard deviation over past time windows [t - W, t].

    Guaranteed strictly causal: at time t_k, only rows with t_k - W <= t_i <= t_k are used.
    """
    times = group["test_time"].values
    vals = group[feature_cols].values
    n_rows = len(group)
    
    result_dict = {}
    for W in windows_days:
        means = np.zeros((n_rows, len(feature_cols)), dtype=np.float64)
        stds = np.zeros((n_rows, len(feature_cols)), dtype=np.float64)
        
        left_idx = 0
        for i in range(n_rows):
            current_t = times[i]
            # Advance left pointer until times[left_idx] >= current_t - W
            while left_idx < i and times[left_idx] < (current_t - W):
                left_idx += 1
            
            window_slice = vals[left_idx : i + 1]
            means[i] = np.mean(window_slice, axis=0)
            if len(window_slice) > 1:
                stds[i] = np.std(window_slice, axis=0, ddof=1)
            else:
                stds[i] = 0.0
                
        for col_idx, col in enumerate(feature_cols):
            result_dict[f"{col}_roll{W}d_mean"] = means[:, col_idx]
            result_dict[f"{col}_roll{W}d_std"] = stds[:, col_idx]
            
    return pd.DataFrame(result_dict, index=group.index)


def compute_causal_baseline_delta(
    group: pd.DataFrame,
    feature_cols: List[str],
    baseline_window_days: float = 7.0
) -> pd.DataFrame:
    """Compute delta from subject baseline: x_t - x_baseline.

    To eliminate any lookahead even within the first week, the baseline reference
    at time t_k is the cumulative mean of observations in [t_0, min(t_k, t_0 + baseline_window_days)].
    """
    times = group["test_time"].values
    vals = group[feature_cols].values
    n_rows = len(group)
    t0 = times[0]
    
    deltas = np.zeros((n_rows, len(feature_cols)), dtype=np.float64)
    running_baseline_sum = np.zeros(len(feature_cols), dtype=np.float64)
    running_baseline_count = 0
    locked_baseline = None

    for i in range(n_rows):
        current_t = times[i]
        if current_t <= (t0 + baseline_window_days):
            running_baseline_sum += vals[i]
            running_baseline_count += 1
            current_base = running_baseline_sum / running_baseline_count
        else:
            if locked_baseline is None:
                locked_baseline = running_baseline_sum / max(1, running_baseline_count)
            current_base = locked_baseline

        deltas[i] = vals[i] - current_base

    res = pd.DataFrame(
        deltas,
        columns=[f"{col}_delta_base" for col in feature_cols],
        index=group.index
    )
    return res


def compute_causal_cumulative_slopes(
    group: pd.DataFrame,
    feature_cols: List[str]
) -> pd.DataFrame:
    """Compute per-subject cumulative linear rate of change (OLS slope) so far.

    For all observations up to time t_k, calculates beta = Cov(t, x) / Var(t).
    If Var(t) < 1e-9 or k < 2, slope is set to 0.0.
    """
    times = group["test_time"].values
    vals = group[feature_cols].values
    n_rows = len(group)
    n_feats = len(feature_cols)

    slopes = np.zeros((n_rows, n_feats), dtype=np.float64)
    
    # Cumulative running statistics
    s_t = 0.0
    s_tt = 0.0
    s_x = np.zeros(n_feats, dtype=np.float64)
    s_tx = np.zeros(n_feats, dtype=np.float64)

    for i in range(n_rows):
        t = times[i]
        x = vals[i]
        k = i + 1

        s_t += t
        s_tt += t * t
        s_x += x
        s_tx += t * x

        if k >= 2:
            var_t = s_tt - (s_t * s_t) / k
            if var_t > 1e-9:
                cov_tx = s_tx - (s_t * s_x) / k
                slopes[i] = cov_tx / var_t
            else:
                slopes[i] = 0.0
        else:
            slopes[i] = 0.0

    return pd.DataFrame(
        slopes,
        columns=[f"{col}_slope_sofar" for col in feature_cols],
        index=group.index
    )


def compute_target_t2_forecast(
    group: pd.DataFrame,
    horizon_days: float = 28.0,
    tolerance_days: float = 7.0,
    target_col: str = "motor_UPDRS"
) -> pd.Series:
    """Target T2: Change in motor_UPDRS over next H days: y_{t+H} - y_t.

    Finds the nearest recording within [t + H - tol, t + H + tol].
    Returns np.nan if no recording falls within the search horizon.
    """
    times = group["test_time"].values
    targets = group[target_col].values
    n_rows = len(group)
    forecast_delta = np.full(n_rows, np.nan, dtype=np.float64)

    for i in range(n_rows):
        current_t = times[i]
        current_y = targets[i]
        target_t = current_t + horizon_days
        min_window = target_t - tolerance_days
        max_window = target_t + tolerance_days

        # Candidate future points
        future_mask = (times > current_t) & (times >= min_window) & (times <= max_window)
        future_indices = np.where(future_mask)[0]

        if len(future_indices) > 0:
            # Pick index closest to target_t
            diffs = np.abs(times[future_indices] - target_t)
            best_idx = future_indices[np.argmin(diffs)]
            forecast_delta[i] = targets[best_idx] - current_y

    return pd.Series(forecast_delta, index=group.index, name="target_t2_forecast_delta")


def compute_target_t3_progression_class(
    df: pd.DataFrame,
    slope_threshold: float = 0.05,
    target_col: str = "motor_UPDRS"
) -> Tuple[pd.Series, pd.DataFrame]:
    """Target T3: Rapid vs Slow Progressor classification by subject-level UPDRS slope.

    Calculates OLS slope of motor_UPDRS over test_time across the entire study per subject.
    Class = 1 (Fast progressor) if slope >= slope_threshold, else 0 (Slow progressor).
    """
    subject_slopes = {}
    for subj, group in df.groupby("subject#"):
        times = group["test_time"].values
        y = group[target_col].values
        if len(times) >= 2 and np.var(times) > 1e-9:
            slope = np.cov(times, y)[0, 1] / np.var(times)
        else:
            slope = 0.0
        subject_slopes[subj] = slope

    slope_df = pd.DataFrame(list(subject_slopes.items()), columns=["subject#", "updrs_slope"])
    slope_df["progression_class"] = (slope_df["updrs_slope"] >= slope_threshold).astype(int)

    # Map back to row-level target series
    row_classes = df["subject#"].map(slope_df.set_index("subject#")["progression_class"])
    row_classes.name = "target_t3_progression_class"
    return row_classes, slope_df


def engineer_progression_features(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    include_covariates: bool = True
) -> pd.DataFrame:
    """Build full time-aware progression feature matrix.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or preprocessed telemonitoring dataframe.
    config : Optional[Dict[str, Any]]
        Configuration parameters dict.
    include_covariates : bool, default=True
        Whether to retain age and sex as features.

    Returns
    -------
    pd.DataFrame
        Enriched feature dataframe sorted by subject and test_time.
    """
    # Guarantee strict temporal ordering per subject
    df_sorted = df.sort_values(["subject#", "test_time"]).reset_index(drop=True).copy()

    feature_cols = [
        "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
        "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA",
        "NHR", "HNR", "RPDE", "DFA", "PPE"
    ]

    h_days = 28.0
    tol_days = 7.0
    slope_thresh = 0.05
    if config:
        h_days = float(config.get("targets", {}).get("t2_forecast", {}).get("horizon_days", 28))
        tol_days = float(config.get("targets", {}).get("t2_forecast", {}).get("tolerance_days", 7))
        slope_thresh = float(config.get("targets", {}).get("t3_progression_class", {}).get("slope_threshold", 0.05))

    engineered_groups = []
    t2_targets = []

    for subj, group in df_sorted.groupby("subject#", sort=False):
        group_df = group.copy()
        
        # 1. Days since baseline
        t0 = group_df["test_time"].iloc[0]
        group_df["days_since_baseline"] = group_df["test_time"] - t0

        # 2. Causal lags
        lags = compute_causal_lags(group_df, feature_cols, lags=[1, 2])

        # 3. Causal rolling statistics (7d and 14d)
        rolls = compute_causal_rolling_stats(group_df, feature_cols, windows_days=[7, 14])

        # 4. Causal delta from baseline
        deltas = compute_causal_baseline_delta(group_df, feature_cols, baseline_window_days=7.0)

        # 5. Causal cumulative linear slopes
        slopes = compute_causal_cumulative_slopes(group_df, feature_cols)

        # 6. Target T2 Forecast delta
        t2_series = compute_target_t2_forecast(group_df, horizon_days=h_days, tolerance_days=tol_days)

        merged_group = pd.concat([group_df, lags, rolls, deltas, slopes], axis=1)
        engineered_groups.append(merged_group)
        t2_targets.append(t2_series)

    final_df = pd.concat(engineered_groups, axis=0).reset_index(drop=True)
    final_df["target_t2_forecast_delta"] = pd.concat(t2_targets, axis=0).reset_index(drop=True)

    # Targets T1 and T3
    final_df["target_t1_nowcast"] = final_df["motor_UPDRS"]
    t3_series, slope_df = compute_target_t3_progression_class(final_df, slope_threshold=slope_thresh)
    final_df["target_t3_progression_class"] = t3_series

    if not include_covariates:
        final_df = final_df.drop(columns=["age", "sex"], errors="ignore")

    logger.info(
        f"Engineered {final_df.shape[1]} total columns for {final_df.shape[0]} records "
        f"across {final_df['subject#'].nunique()} subjects."
    )
    return final_df
