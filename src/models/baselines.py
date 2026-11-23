"""Mandatory clinical and statistical progression baselines for Track A.

Includes:
1. Training Mean Baseline
2. Persistence Baseline (last known UPDRS)
3. Per-Subject Linear Extrapolation Baseline
4. Regularized Linear Model (Ridge / ElasticNet)
5. Linear Mixed-Effects Model (LMM via statsmodels)
"""
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf

from src.utils.logging import get_logger

logger = get_logger("models.baselines")


class MeanBaseline(BaseEstimator, RegressorMixin):
    """Predict the global training mean."""
    def __init__(self):
        self.mean_ = 0.0

    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.mean_ = float(np.nanmean(y_arr))
        return self

    def predict(self, X):
        n = len(X)
        return np.full(n, self.mean_, dtype=np.float64)


class PersistenceBaseline(BaseEstimator, RegressorMixin):
    """Predict the patient's last observed UPDRS value.

    For a new observation at visit k of subject s:
    Predicts y_{k-1}. For the initial observation (k=0) where no prior visit exists,
    falls back to the training mean.
    """
    def __init__(self, fallback_mean: float = 21.3):
        self.fallback_mean = fallback_mean
        self.train_mean_ = fallback_mean

    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.train_mean_ = float(np.nanmean(y_arr))
        return self

    def predict_subject_series(self, subject_df: pd.DataFrame, target_col: str = "motor_UPDRS") -> np.ndarray:
        """Predict persistence along a subject's longitudinal timeline."""
        y_true = subject_df[target_col].values
        n = len(y_true)
        preds = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if i == 0:
                preds[i] = self.train_mean_
            else:
                preds[i] = y_true[i - 1]
        return preds


class LinearExtrapolationBaseline(BaseEstimator, RegressorMixin):
    """Per-subject linear trajectory extrapolation from observations so far."""
    def __init__(self, fallback_mean: float = 21.3):
        self.fallback_mean = fallback_mean
        self.train_mean_ = fallback_mean

    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.train_mean_ = float(np.nanmean(y_arr))
        return self

    def predict_subject_series(
        self,
        subject_df: pd.DataFrame,
        time_col: str = "test_time",
        target_col: str = "motor_UPDRS"
    ) -> np.ndarray:
        """Extrapolate linear trend per subject using only visits up to time t."""
        times = subject_df[time_col].values
        targets = subject_df[target_col].values
        n = len(times)
        preds = np.zeros(n, dtype=np.float64)

        for i in range(n):
            if i < 2:
                preds[i] = targets[0] if i == 1 else self.train_mean_
            else:
                past_t = times[:i]
                past_y = targets[:i]
                var_t = np.var(past_t)
                if var_t > 1e-9:
                    slope = np.cov(past_t, past_y)[0, 1] / var_t
                    intercept = np.mean(past_y) - slope * np.mean(past_t)
                    preds[i] = intercept + slope * times[i]
                else:
                    preds[i] = np.mean(past_y)
        return preds


class LinearMixedEffectsBaseline(BaseEstimator, RegressorMixin):
    """Linear Mixed-Effects Model (LMM) with random intercept and slope per subject.

    Clinical benchmark: models population fixed effects and subject-specific trajectories.
    NOTE ON UNSEEN SUBJECT EVALUATION:
    For unseen test subjects in subject-wise cross-validation, subject-specific random
    effects cannot be estimated. Predictions evaluate strictly using population-level
    fixed effects: y_hat = X_test @ beta_fixed. Because individual UPDRS baseline offsets
    have high variance (Group Var ~ 42.2) while voice feature fixed effects explain negligible
    incremental variance, population fixed-effect predictions on unseen subjects
    naturally collapse to near the training mean (MAE ~7.11 vs Mean baseline ~7.11).
    """
    def __init__(self, formula: Optional[str] = None):
        if formula is None:
            self.formula = (
                "target ~ days_since_baseline + age + sex + PPE + HNR + DFA + RPDE"
            )
        else:
            self.formula = formula
        self.model_ = None
        self.fitted_ = None
        self.fixed_params_ = None
        self.fallback_mean_ = 21.3

    def fit(self, train_df: pd.DataFrame, target_col: str = "motor_UPDRS", subject_col: str = "subject#"):
        data = train_df.copy()
        data["target"] = data[target_col]
        self.fallback_mean_ = float(data["target"].mean())

        # Clean column names for formula compatibility
        rename_map = {
            "Jitter(%)": "Jitter_pct",
            "Shimmer(dB)": "Shimmer_dB",
            subject_col: "subject_id"
        }
        data = data.rename(columns=rename_map)

        try:
            self.model_ = smf.mixedlm(
                self.formula,
                data=data,
                groups=data["subject_id"],
                re_formula="~days_since_baseline"
            )
            self.fitted_ = self.model_.fit(disp=False)
            self.fixed_params_ = self.fitted_.params.to_dict()
            logger.info("Fitted Linear Mixed-Effects Model successfully.")
        except Exception as e:
            logger.warning(f"LMM fit encountered error: {e}. Falling back to fixed effects OLS.")
            ols_formula = self.formula.replace("days_since_baseline", "days_since_baseline")
            self.fitted_ = smf.ols(ols_formula, data=data).fit()
            self.fixed_params_ = self.fitted_.params.to_dict()

        return self

    def predict(self, test_df: pd.DataFrame, subject_col: str = "subject#") -> np.ndarray:
        data = test_df.copy()
        rename_map = {
            "Jitter(%)": "Jitter_pct",
            "Shimmer(dB)": "Shimmer_dB",
            subject_col: "subject_id"
        }
        data = data.rename(columns=rename_map)

        try:
            preds = self.fitted_.predict(data)
            preds_arr = np.array(preds, dtype=np.float64, copy=True)
            # Impute any NaNs with fallback
            preds_arr[np.isnan(preds_arr)] = self.fallback_mean_
            return preds_arr
        except Exception as e:
            logger.warning(f"LMM predict fallback: {e}")
            return np.full(len(test_df), self.fallback_mean_, dtype=np.float64)


def create_ridge_pipeline(cv_folds: int = 5) -> Pipeline:
    """Build cross-validated Ridge regression pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-3, 4, 20), cv=cv_folds))
    ])


def create_elasticnet_pipeline(cv_folds: int = 5) -> Pipeline:
    """Build cross-validated ElasticNet regression pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("elasticnet", ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.99],
            alphas=np.logspace(-3, 3, 15),
            cv=cv_folds,
            random_state=42,
            max_iter=3000
        ))
    ])
