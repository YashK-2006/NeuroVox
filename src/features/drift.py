"""Feature drift detection and out-of-distribution surveillance.

Compares new incoming voice recordings against the reference training population:
- Point-level out-of-range bounds (1st and 99th percentiles, 3-sigma thresholds).
- Batch-level Population Stability Index (PSI) with decile binning.
- Two-sample Kolmogorov-Smirnov (KS) distributional divergence testing.
- Actionable warnings when acoustic features deviate from training priors.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from src.features.audio import FEATURE_NAMES
from src.utils.logging import get_logger

logger = get_logger("features.drift")


@dataclass
class SingleFeatureDrift:
    """Drift and range diagnostics for one acoustic biomarker."""

    name: str
    observed_value: float
    ref_median: float
    ref_p01: float
    ref_p99: float
    z_score: float
    is_out_of_range: bool
    is_severe_outlier: bool
    diagnostic: str


@dataclass
class FeatureDriftReport:
    """Comprehensive drift analysis comparing recordings to reference training distribution."""

    overall_status: str  # 'NORMAL', 'MODERATE_DRIFT', 'SEVERE_DRIFT'
    has_out_of_range_warnings: bool
    drifted_feature_names: List[str]
    features_drift: Dict[str, SingleFeatureDrift]
    psi_scores: Dict[str, float] = field(default_factory=dict)
    ks_pvalues: Dict[str, float] = field(default_factory=dict)
    summary_message: str = ""


class ReferenceDistributionProfile:
    """Precomputed statistical quantiles from the reference training cohort."""

    def __init__(self, ref_df: pd.DataFrame, feature_names: List[str] = FEATURE_NAMES):
        self.feature_names = [f for f in feature_names if f in ref_df.columns]
        self.stats: Dict[str, Dict[str, float]] = {}
        self.reference_data: Dict[str, np.ndarray] = {}

        for f in self.feature_names:
            series = ref_df[f].dropna().values
            self.reference_data[f] = series
            self.stats[f] = {
                "mean": float(np.mean(series)),
                "std": float(np.std(series) + 1e-9),
                "p01": float(np.percentile(series, 1)),
                "p05": float(np.percentile(series, 5)),
                "p25": float(np.percentile(series, 25)),
                "p50": float(np.percentile(series, 50)),
                "p75": float(np.percentile(series, 75)),
                "p95": float(np.percentile(series, 95)),
                "p99": float(np.percentile(series, 99)),
                "min": float(np.min(series)),
                "max": float(np.max(series)),
            }

    def check_single_recording(self, feature_dict: Dict[str, float]) -> FeatureDriftReport:
        """Check a single incoming phonation against reference population bounds."""
        drifts: Dict[str, SingleFeatureDrift] = {}
        drifted_names: List[str] = []
        has_out_of_range = False
        has_severe_outlier = False

        for f in self.feature_names:
            if f not in feature_dict:
                continue
            val = float(feature_dict[f])
            f_stats = self.stats[f]

            z = (val - f_stats["mean"]) / f_stats["std"]
            out_of_range = (val < f_stats["p01"]) or (val > f_stats["p99"])
            severe = abs(z) > 3.5

            diag = "Normal"
            if severe:
                diag = f"Severe Outlier (z={z:.1f})"
                has_severe_outlier = True
                drifted_names.append(f)
            elif out_of_range:
                diag = f"Out of 1st-99th percentile range [{f_stats['p01']:.3f}, {f_stats['p99']:.3f}]"
                has_out_of_range = True
                drifted_names.append(f)

            drifts[f] = SingleFeatureDrift(
                name=f,
                observed_value=round(val, 5),
                ref_median=round(f_stats["p50"], 5),
                ref_p01=round(f_stats["p01"], 5),
                ref_p99=round(f_stats["p99"], 5),
                z_score=round(z, 2),
                is_out_of_range=out_of_range,
                is_severe_outlier=severe,
                diagnostic=diag,
            )

        if has_severe_outlier:
            overall = "SEVERE_DRIFT"
            msg = f"⚠️ Severe Outlier Alert: {len(drifted_names)} acoustic features lie far beyond training distribution."
        elif has_out_of_range:
            overall = "MODERATE_DRIFT"
            msg = f"⚠️ Range Warning: {len(drifted_names)} features fall outside 1st–99th training percentiles."
        else:
            overall = "NORMAL"
            msg = "✅ Distribution Check: All acoustic biomarkers conform to reference training distributions."

        return FeatureDriftReport(
            overall_status=overall,
            has_out_of_range_warnings=has_out_of_range or has_severe_outlier,
            drifted_feature_names=drifted_names,
            features_drift=drifts,
            summary_message=msg,
        )

    def compute_batch_psi_ks(self, sample_df: pd.DataFrame) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Compute PSI and two-sample KS test for a sample batch vs reference cohort."""
        psi_scores = {}
        ks_pvalues = {}

        for f in self.feature_names:
            if f not in sample_df.columns:
                continue
            samp_data = sample_df[f].dropna().values
            if len(samp_data) < 5:
                continue

            ref_data = self.reference_data[f]

            # Two-sample KS test
            ks_res = sp_stats.ks_2samp(ref_data, samp_data)
            ks_pvalues[f] = round(float(ks_res.pvalue), 4)

            # PSI via 10 deciles
            quantiles = np.percentile(ref_data, np.linspace(0, 100, 11))
            quantiles[0] = -np.inf
            quantiles[-1] = np.inf

            ref_counts, _ = np.histogram(ref_data, bins=quantiles)
            samp_counts, _ = np.histogram(samp_data, bins=quantiles)

            ref_pct = (ref_counts + 1e-4) / (len(ref_data) + 1e-3)
            samp_pct = (samp_counts + 1e-4) / (len(samp_data) + 1e-3)

            psi = float(np.sum((samp_pct - ref_pct) * np.log(samp_pct / ref_pct)))
            psi_scores[f] = round(psi, 4)

        return psi_scores, ks_pvalues


def get_default_telemonitoring_profile() -> ReferenceDistributionProfile:
    """Load or generate reference profile from telemonitoring raw dataset."""
    raw_path = Path("data/raw/telemonitoring.csv")
    if raw_path.is_file():
        df = pd.read_csv(raw_path)
        rename_map = {
            "Jitter(%)": "MDVP:Jitter(%)",
            "Jitter(Abs)": "MDVP:Jitter(Abs)",
            "Jitter:RAP": "MDVP:RAP",
            "Jitter:PPQ5": "MDVP:PPQ",
            "Jitter:DDP": "Jitter:DDP",
            "Shimmer": "MDVP:Shimmer",
            "Shimmer(dB)": "MDVP:Shimmer(dB)",
            "Shimmer:APQ3": "Shimmer:APQ3",
            "Shimmer:APQ5": "Shimmer:APQ5",
            "Shimmer:APQ11": "MDVP:APQ",
            "Shimmer:DDA": "Shimmer:DDA",
        }
        df_clean = df.rename(columns=rename_map)
        return ReferenceDistributionProfile(df_clean)
    else:
        # Fallback profile using known standard ranges
        dummy = pd.DataFrame({
            "MDVP:Fo(Hz)": np.random.normal(180.0, 30.0, 500),
            "MDVP:Jitter(%)": np.random.exponential(0.006, 500),
            "MDVP:Shimmer": np.random.exponential(0.03, 500),
            "HNR": np.random.normal(21.0, 4.0, 500),
        })
        return ReferenceDistributionProfile(dummy)
