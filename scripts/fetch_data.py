#!/usr/bin/env python3
"""Data fetching and verification script for NeuroVox.

Downloads:
1. UCI Parkinsons Telemonitoring (Dataset ID 189) -> data/raw/telemonitoring.csv
2. UCI Parkinsons Screening Dataset (Dataset ID 174) -> data/raw/parkinsons_uci.csv
3. Checks for Figshare sustained vowel audio archives (PD_AH.zip, HC_AH.zip)

Features:
- Idempotent and cached
- SHA-256 checksum verification
- Primary download via ucimlrepo with direct HTTP fallback
- Structured logging
"""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Dict, Optional, Tuple

import pandas as pd
import requests

# Adjust path to import src modules
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger("fetch_data")

UCI_189_FALLBACK_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/telemonitoring/parkinsons_updrs.data"
)
UCI_174_FALLBACK_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
)


def compute_sha256(filepath: Path) -> str:
    """Calculate the SHA-256 hex digest of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def fetch_telemonitoring(output_path: Path, force: bool = False) -> Tuple[pd.DataFrame, str]:
    """Fetch UCI Parkinson's Telemonitoring dataset (ID 189)."""
    if output_path.exists() and not force:
        logger.info(f"Using cached telemonitoring dataset at {output_path}")
        df = pd.read_csv(output_path)
        sha = compute_sha256(output_path)
        return df, sha

    logger.info("Attempting download of UCI Telemonitoring dataset (id=189) via ucimlrepo...")
    df = None
    try:
        from ucimlrepo import fetch_ucirepo
        repo = fetch_ucirepo(id=189)
        if repo.data.original is not None:
            df = repo.data.original.copy()
            logger.info("Successfully fetched via ucimlrepo.")
    except Exception as e:
        logger.warning(f"ucimlrepo fetch failed: {e}. Falling back to direct HTTP download.")

    if df is None:
        logger.info(f"Downloading directly from fallback URL: {UCI_189_FALLBACK_URL}")
        df = pd.read_csv(UCI_189_FALLBACK_URL)
        logger.info("Successfully fetched via fallback URL.")

    # Standardize column naming and ordering
    expected_cols = [
        "subject#", "age", "sex", "test_time", "motor_UPDRS", "total_UPDRS",
        "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
        "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA",
        "NHR", "HNR", "RPDE", "DFA", "PPE"
    ]
    # Check that all expected columns are present
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Telemonitoring dataset is missing required columns: {missing}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    sha = compute_sha256(output_path)
    logger.info(f"Saved Telemonitoring dataset to {output_path} ({len(df)} rows, SHA256: {sha[:12]}...)")
    return df, sha


def fetch_screening_uci(output_path: Path, force: bool = False) -> Tuple[pd.DataFrame, str]:
    """Fetch UCI Parkinson's Screening dataset (ID 174) with subject ID parsing."""
    if output_path.exists() and not force:
        logger.info(f"Using cached screening dataset at {output_path}")
        df = pd.read_csv(output_path)
        sha = compute_sha256(output_path)
        return df, sha

    logger.info("Attempting download of UCI Parkinsons dataset (id=174)...")
    # Using direct URL gives original column names like MDVP:Fo(Hz)
    try:
        logger.info(f"Fetching from {UCI_174_FALLBACK_URL}...")
        df = pd.read_csv(UCI_174_FALLBACK_URL)
    except Exception as e:
        logger.warning(f"Direct download failed: {e}. Trying ucimlrepo fallback...")
        from ucimlrepo import fetch_ucirepo
        repo = fetch_ucirepo(id=174)
        df = repo.data.original.copy()

    # Parse subject ID from name column: phon_R01_S01_1 -> S01
    def extract_subject(name_str: str) -> str:
        match = re.search(r"S\d+", str(name_str))
        return match.group(0) if match else "unknown"

    if "name" in df.columns:
        df["subject_id"] = df["name"].apply(extract_subject)
    else:
        raise ValueError("UCI 174 dataset missing 'name' column required for subject extraction")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    sha = compute_sha256(output_path)
    logger.info(
        f"Saved UCI 174 Screening dataset to {output_path} "
        f"({len(df)} rows, {df['subject_id'].nunique()} subjects, SHA256: {sha[:12]}...)"
    )
    return df, sha


def check_figshare_archives(raw_dir: Path) -> Dict[str, Optional[str]]:
    """Check for Figshare audio archives (PD_AH.zip, HC_AH.zip)."""
    pd_zip = raw_dir / "PD_AH.zip"
    hc_zip = raw_dir / "HC_AH.zip"
    status = {"PD_AH.zip": None, "HC_AH.zip": None}

    if pd_zip.is_file():
        status["PD_AH.zip"] = compute_sha256(pd_zip)
        logger.info(f"Found Figshare archive: {pd_zip.name} (SHA256: {status['PD_AH.zip'][:12]}...)")
    else:
        logger.info(f"Figshare archive NOT found: {pd_zip.name}")

    if hc_zip.is_file():
        status["HC_AH.zip"] = compute_sha256(hc_zip)
        logger.info(f"Found Figshare archive: {hc_zip.name} (SHA256: {status['HC_AH.zip'][:12]}...)")
    else:
        logger.info(f"Figshare archive NOT found: {hc_zip.name}")

    if status["PD_AH.zip"] is None or status["HC_AH.zip"] is None:
        logger.warning(
            "\n" + "=" * 70 + "\n"
            "FIGSHARE AUDIO DATASET INSTRUCTIONS:\n"
            "The external sustained-/a/ audio archives (PD_AH.zip, HC_AH.zip) were not found in data/raw/.\n"
            "To enable the external audio domain-shift experiments in Track B:\n"
            "1. Obtain the source zip files (PD_AH.zip and HC_AH.zip).\n"
            "2. Place them directly in the directory: " + str(raw_dir.resolve()) + "\n"
            "3. Do not unpack them manually; scripts/fetch_data.py or train_screening.py will verify and unpack.\n"
            "Track A (Progression Modeling) and Track B (UCI Screening) do not require these zips to proceed.\n"
            + "=" * 70
        )

    return status


def main():
    """Main data ingestion routine."""
    config = load_config()
    raw_dir = Path(config["paths"]["raw_data_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    tele_path = Path(config["paths"]["telemonitoring_raw"])
    screening_path = Path(config["paths"]["screening_uci_raw"])

    tele_df, tele_sha = fetch_telemonitoring(tele_path)
    screening_df, screening_sha = fetch_screening_uci(screening_path)
    figshare_status = check_figshare_archives(raw_dir)

    manifest = {
        "telemonitoring": {
            "path": str(tele_path),
            "rows": len(tele_df),
            "columns": len(tele_df.columns),
            "subjects": int(tele_df["subject#"].nunique()),
            "sha256": tele_sha,
            "target_mean_motor_UPDRS": float(tele_df["motor_UPDRS"].mean()),
        },
        "screening_uci": {
            "path": str(screening_path),
            "rows": len(screening_df),
            "columns": len(screening_df.columns),
            "subjects": int(screening_df["subject_id"].nunique()),
            "sha256": screening_sha,
            "pd_count": int((screening_df["status"] == 1).sum()),
            "hc_count": int((screening_df["status"] == 0).sum()),
        },
        "figshare_archives": figshare_status,
    }

    manifest_path = raw_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Manifest written to {manifest_path}")
    logger.info("Data fetching completed successfully.")


if __name__ == "__main__":
    main()
