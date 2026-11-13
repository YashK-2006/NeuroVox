"""SQLite patient history store and longitudinal feature generator.

Provides persistent tracking of longitudinal telemonitoring visits:
- SQLite table schema storing visit date, audio filenames, acoustic biomarkers,
  quality validation flags, model predictions, and prediction intervals.
- On-the-fly computation of causal time-aware features from historical visits.
- User consent and academic prototype verification screen support.
- CSV export capability for clinical study audits.
"""
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.features.audio import FEATURE_NAMES
from src.utils.logging import get_logger

logger = get_logger("data.patient_store")

DEFAULT_DB_PATH = Path("data/patient_history.db")


def get_db_connection(db_path: Union[str, Path] = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open or create the SQLite patient store connection."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_patient_db(db_path: Union[str, Path] = DEFAULT_DB_PATH):
    """Initialize SQLite schema for longitudinal patient visits."""
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS patient_visits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                visit_date TEXT NOT NULL,
                days_since_baseline REAL NOT NULL,
                audio_filename TEXT,
                quality_status TEXT NOT NULL,
                quality_snr_db REAL,
                quality_voiced_fraction REAL,
                f0_hz REAL,
                jitter_pct REAL,
                shimmer_local REAL,
                hnr_db REAL,
                biomarkers_json TEXT NOT NULL,
                predicted_updrs REAL,
                prediction_lower_ci REAL,
                prediction_upper_ci REAL,
                user_consent INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_patient ON patient_visits (patient_id, visit_date)")
        conn.commit()


def save_patient_visit(
    patient_id: str,
    visit_date: Union[str, datetime],
    biomarkers: Dict[str, float],
    quality_status: str = "PASS",
    quality_snr_db: Optional[float] = None,
    quality_voiced_fraction: Optional[float] = None,
    audio_filename: Optional[str] = None,
    predicted_updrs: Optional[float] = None,
    prediction_lower_ci: Optional[float] = None,
    prediction_upper_ci: Optional[float] = None,
    user_consent: bool = True,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> int:
    """Store a patient telemonitoring visit in SQLite."""
    init_patient_db(db_path)

    if isinstance(visit_date, datetime):
        visit_date_str = visit_date.isoformat()
    else:
        visit_date_str = str(visit_date)

    # Determine days since baseline by checking prior visits
    history = get_patient_history(patient_id, db_path=db_path)
    if len(history) > 0:
        first_date_str = history["visit_date"].min()
        try:
            d0 = datetime.fromisoformat(first_date_str)
            d_curr = datetime.fromisoformat(visit_date_str)
            days_since = float(max(0.0, (d_curr - d0).total_seconds() / 86400.0))
        except Exception:
            days_since = float(len(history) * 7.0)
    else:
        days_since = 0.0

    now_str = datetime.now().isoformat()
    f0 = biomarkers.get("MDVP:Fo(Hz)", 0.0)
    jitter = biomarkers.get("MDVP:Jitter(%)", 0.0)
    shimmer = biomarkers.get("MDVP:Shimmer", 0.0)
    hnr = biomarkers.get("HNR", 0.0)

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO patient_visits (
                patient_id, visit_date, days_since_baseline, audio_filename,
                quality_status, quality_snr_db, quality_voiced_fraction,
                f0_hz, jitter_pct, shimmer_local, hnr_db, biomarkers_json,
                predicted_updrs, prediction_lower_ci, prediction_upper_ci,
                user_consent, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            str(patient_id), visit_date_str, days_since, audio_filename,
            quality_status, quality_snr_db, quality_voiced_fraction,
            f0, jitter, shimmer, hnr, json.dumps(biomarkers),
            predicted_updrs, prediction_lower_ci, prediction_upper_ci,
            1 if user_consent else 0, now_str
        ))
        conn.commit()
        return cursor.lastrowid


def get_patient_history(patient_id: str, db_path: Union[str, Path] = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Retrieve all historical visits for a given patient ordered chronologically."""
    init_patient_db(db_path)
    with get_db_connection(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM patient_visits WHERE patient_id = ? ORDER BY visit_date ASC",
            conn,
            params=(str(patient_id),)
        )
    return df


def compute_time_aware_features_from_history(
    patient_id: str,
    new_biomarkers: Dict[str, float],
    new_visit_date: Union[str, datetime],
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> Dict[str, float]:
    """Compute strictly causal time-aware features from historical visits in SQLite.

    Features generated:
    - days_since_baseline
    - lag_1 values for all 16 biomarkers
    - delta from subject's initial baseline week
    - cumulative OLS slope so far
    - rolling 7-day and 14-day means
    """
    history_df = get_patient_history(patient_id, db_path=db_path)

    if isinstance(new_visit_date, datetime):
        new_dt = new_visit_date
    else:
        try:
            new_dt = datetime.fromisoformat(str(new_visit_date))
        except Exception:
            new_dt = datetime.now()

    features: Dict[str, float] = {}

    if len(history_df) == 0:
        # First visit: baseline defaults
        features["days_since_baseline"] = 0.0
        for f in FEATURE_NAMES:
            v = float(new_biomarkers.get(f, 0.0))
            features[f] = v
            features[f"{f}_lag1"] = v
            features[f"{f}_delta_base"] = 0.0
            features[f"{f}_slope_sofar"] = 0.0
            features[f"{f}_roll_mean_7d"] = v
            features[f"{f}_roll_mean_14d"] = v
        return features

    # Reconstruct historical biomarker series
    times_list = []
    bio_history: Dict[str, List[float]] = {f: [] for f in FEATURE_NAMES}

    for _, row in history_df.iterrows():
        try:
            d = datetime.fromisoformat(row["visit_date"])
        except Exception:
            d = new_dt
        times_list.append(d)
        row_bio = json.loads(row["biomarkers_json"])
        for f in FEATURE_NAMES:
            bio_history[f].append(float(row_bio.get(f, 0.0)))

    # Compute days since first visit
    d0 = times_list[0]
    days_since_base = float(max(0.0, (new_dt - d0).total_seconds() / 86400.0))
    features["days_since_baseline"] = days_since_base

    # Compute time series arrays
    days_arr = np.array([(d - d0).total_seconds() / 86400.0 for d in times_list] + [days_since_base])

    for f in FEATURE_NAMES:
        curr_val = float(new_biomarkers.get(f, 0.0))
        hist_vals = bio_history[f]
        full_series = np.array(hist_vals + [curr_val])

        # 1. Base value
        features[f] = curr_val

        # 2. Lag 1 (value from immediate previous visit)
        features[f"{f}_lag1"] = float(hist_vals[-1]) if len(hist_vals) > 0 else curr_val

        # 3. Delta from initial baseline (visits within first 7 days)
        baseline_mask = days_arr[:-1] <= 7.0
        if np.any(baseline_mask):
            base_val = float(np.mean(np.array(hist_vals)[baseline_mask]))
        else:
            base_val = float(hist_vals[0]) if len(hist_vals) > 0 else curr_val
        features[f"{f}_delta_base"] = curr_val - base_val

        # 4. Cumulative OLS slope so far
        if len(days_arr) >= 2 and np.var(days_arr) > 1e-6:
            cov = np.cov(days_arr, full_series)[0, 1]
            var_t = np.var(days_arr, ddof=1)
            slope = float(cov / var_t) if var_t > 1e-9 else 0.0
        else:
            slope = 0.0
        features[f"{f}_slope_sofar"] = slope

        # 5. Continuous rolling 7d & 14d means
        win7_mask = (days_arr >= days_since_base - 7.0) & (days_arr <= days_since_base)
        features[f"{f}_roll_mean_7d"] = float(np.mean(full_series[win7_mask]))

        win14_mask = (days_arr >= days_since_base - 14.0) & (days_arr <= days_since_base)
        features[f"{f}_roll_mean_14d"] = float(np.mean(full_series[win14_mask]))

    return features


def export_patient_history_csv(patient_id: str, out_path: Optional[Union[str, Path]] = None, db_path: Union[str, Path] = DEFAULT_DB_PATH) -> Path:
    """Export all visits for a patient to a formatted CSV file."""
    df = get_patient_history(patient_id, db_path=db_path)
    if out_path is None:
        out_path = Path(f"data/export_patient_{patient_id}_history.csv")
    else:
        out_path = Path(out_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(f"Exported {len(df)} visits for Patient {patient_id} to {out_path}")
    return out_path
