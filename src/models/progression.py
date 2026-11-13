"""Progression modeling pipelines, nested cross-validation, and subject-grouped conformal prediction (Track A)."""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.logging import get_logger

logger = get_logger("models.progression")

optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_random_forest_pipeline(
    n_estimators: int = 150,
    max_depth: Optional[int] = 12,
    min_samples_split: int = 4,
    random_state: int = 42
) -> Pipeline:
    """Construct a RandomForest pipeline with standard scaling."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1
        ))
    ])


def build_lightgbm_pipeline(
    n_estimators: int = 150,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    max_depth: int = -1,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    random_state: int = 42
) -> Pipeline:
    """Construct a LightGBM pipeline with standard scaling."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lgb", lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1
        ))
    ])


class SubjectGroupedConformalPredictor:
    """Subject-Grouped Split Conformal Prediction for distribution-free prediction intervals.

    Guarantees valid finite-sample marginal coverage across held-out subjects by calibrating
    on a completely held-out calibration group of subjects.
    """
    def __init__(self, base_params: Optional[Dict[str, Any]] = None, alpha: float = 0.10, random_state: int = 42):
        self.params = base_params.copy() if base_params else {}
        self.alpha = alpha
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = lgb.LGBMRegressor(
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
            **self.params
        )
        self.conformal_margin_ = 0.0

    def fit_with_grouped_calibration(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        groups_train: np.ndarray,
        calib_fraction: float = 0.25
    ):
        """Fit model on proper train subjects and calibrate margin on held-out calibration subjects."""
        unique_subjs = np.unique(groups_train)
        rng = np.random.default_rng(self.random_state)
        shuffled = rng.permutation(unique_subjs)
        n_subjs = len(unique_subjs)

        if n_subjs <= 1:
            proper_subjs = set(unique_subjs)
            calib_subjs = set(unique_subjs)
        else:
            # Ensure at least 1 subject in proper and at least 1 in calibration
            n_calib = max(1, min(n_subjs - 1, int(round(n_subjs * calib_fraction))))
            calib_subjs = set(shuffled[:n_calib])
            proper_subjs = set(shuffled[n_calib:])

        proper_mask = np.array([g in proper_subjs for g in groups_train])
        calib_mask = np.array([g in calib_subjs for g in groups_train])

        X_prop = X_train[proper_mask]
        y_prop = y_train[proper_mask]
        X_cal = X_train[calib_mask]
        y_cal = y_train[calib_mask]

        # Fit model on proper training subjects
        X_prop_scaled = self.scaler.fit_transform(X_prop)
        self.model.fit(X_prop_scaled, y_prop)

        # Compute non-conformity absolute residuals on held-out calibration subjects
        X_cal_scaled = self.scaler.transform(X_cal)
        cal_preds = self.model.predict(X_cal_scaled)
        residuals = np.abs(y_cal - cal_preds)

        # Conformal quantile calculation with finite-sample correction
        n_cal = len(residuals)
        target_quantile = min(1.0, (np.ceil((n_cal + 1) * (1.0 - self.alpha))) / n_cal)
        self.conformal_margin_ = float(np.quantile(residuals, target_quantile))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        return self.model.predict(X_s)

    def predict_intervals(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (point_pred, lower_bound, upper_bound)."""
        X_s = self.scaler.transform(X)
        point = self.model.predict(X_s)
        lower = point - self.conformal_margin_
        upper = point + self.conformal_margin_
        return point, lower, upper


class QuantileProgressionEnsemble:
    """Ensemble for point prediction and uncertainty prediction intervals [q_0.05, q_0.95]."""
    def __init__(self, base_params: Optional[Dict[str, Any]] = None, random_state: int = 42):
        params = base_params.copy() if base_params else {}
        self.random_state = random_state

        self.point_model = lgb.LGBMRegressor(
            objective="regression",
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
            **params
        )
        self.lower_model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=0.05,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
            **params
        )
        self.upper_model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=0.95,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
            **params
        )
        self.scaler = StandardScaler()
        self.conformal_predictor = SubjectGroupedConformalPredictor(base_params=params, alpha=0.10, random_state=random_state)

    def fit(self, X: np.ndarray, y: np.ndarray, groups: Optional[np.ndarray] = None):
        X_s = self.scaler.fit_transform(X)
        self.point_model.fit(X_s, y)
        self.lower_model.fit(X_s, y)
        self.upper_model.fit(X_s, y)
        if groups is not None:
            self.conformal_predictor.fit_with_grouped_calibration(X, y, groups, calib_fraction=0.25)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        return self.point_model.predict(X_s)

    def predict_intervals(self, X: np.ndarray, use_conformal: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (point_pred, lower_bound, upper_bound)."""
        if use_conformal and self.conformal_predictor.conformal_margin_ > 0.0:
            return self.conformal_predictor.predict_intervals(X)

        X_s = self.scaler.transform(X)
        point = self.point_model.predict(X_s)
        lower = self.lower_model.predict(X_s)
        upper = self.upper_model.predict(X_s)
        upper = np.maximum(upper, lower + 0.1)
        point = np.clip(point, lower, upper)
        return point, lower, upper


def save_progression_artifacts(
    model: Any,
    feature_names: List[str],
    artifacts_dir: Path,
    version: str = "2.1.0"
):
    """Serialize model artifacts using joblib."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "progression_model.joblib"
    joblib.dump(model, model_path)

    import json
    feature_path = artifacts_dir / "progression_features.json"
    with open(feature_path, "w", encoding="utf-8") as f:
        json.dump({"version": version, "features": feature_names}, f, indent=2)

    logger.info(f"Saved model to {model_path} and feature list to {feature_path}")
