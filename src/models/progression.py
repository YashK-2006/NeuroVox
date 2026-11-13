"""Progression modeling pipelines and nested cross-validation (Track A)."""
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

# Suppress Optuna logging verbosity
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


def tune_lightgbm_optuna(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_trials: int = 25,
    random_state: int = 42
) -> Dict[str, Any]:
    """Tune LightGBM hyperparameters with Optuna using subject-grouped internal CV."""
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import mean_absolute_error

    gkf = GroupKFold(n_splits=3)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200, step=25),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "random_state": random_state,
            "verbose": -1,
            "n_jobs": -1
        }

        fold_maes = []
        for train_idx, val_idx in gkf.split(X, y, groups=groups):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_va, y_val = X[val_idx], y[val_idx]

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_va_s = scaler.transform(X_va)

            model = lgb.LGBMRegressor(**params)
            model.fit(X_tr_s, y_tr)
            preds = model.predict(X_va_s)
            fold_maes.append(mean_absolute_error(y_val, preds))

        return float(np.mean(fold_maes))

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    logger.info(f"Optuna Best MAE: {study.best_value:.4f} with params: {study.best_params}")
    return study.best_params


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

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_s = self.scaler.fit_transform(X)
        self.point_model.fit(X_s, y)
        self.lower_model.fit(X_s, y)
        self.upper_model.fit(X_s, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        return self.point_model.predict(X_s)

    def predict_intervals(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (point_pred, lower_bound_0.05, upper_bound_0.95)."""
        X_s = self.scaler.transform(X)
        point = self.point_model.predict(X_s)
        lower = self.lower_model.predict(X_s)
        upper = self.upper_model.predict(X_s)
        # Ensure monotonic bounds
        upper = np.maximum(upper, lower + 0.1)
        point = np.clip(point, lower, upper)
        return point, lower, upper


def save_progression_artifacts(
    model: Any,
    feature_names: List[str],
    artifacts_dir: Path,
    version: str = "2.0.0"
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
