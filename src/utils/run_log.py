"""Experiment run logger for recording training runs into artifacts/run_log.jsonl.

Records:
- Pipeline run ID and ISO timestamp
- Git commit hash
- Configuration file SHA256 hash
- Random seed
- Metric payload summary
- Execution duration
"""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, Optional, Union

from src.utils.logging import get_logger

logger = get_logger("utils.run_log")

DEFAULT_RUN_LOG_PATH = Path("artifacts/run_log.jsonl")
DEFAULT_CONFIG_PATH = Path("config.yaml")


def get_git_commit_hash() -> str:
    """Retrieve current HEAD git commit hash."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip()
    except Exception:
        return "UNKNOWN_COMMIT"


def get_config_hash(config_path: Union[str, Path] = DEFAULT_CONFIG_PATH) -> str:
    """Compute SHA256 digest of project config file."""
    p = Path(config_path)
    if not p.is_file():
        return "NO_CONFIG_FILE"
    try:
        content = p.read_bytes()
        return hashlib.sha256(content).hexdigest()
    except Exception:
        return "CONFIG_HASH_ERROR"


def log_pipeline_run(
    pipeline_name: str,
    metrics: Dict[str, Any],
    seed: int = 42,
    duration_seconds: Optional[float] = None,
    notes: str = "",
    config_path: Union[str, Path] = DEFAULT_CONFIG_PATH,
    log_path: Union[str, Path] = DEFAULT_RUN_LOG_PATH,
) -> Dict[str, Any]:
    """Append a structured run record to artifacts/run_log.jsonl."""
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    git_hash = get_git_commit_hash()
    cfg_hash = get_config_hash(config_path)
    timestamp = datetime.now().isoformat()

    record = {
        "timestamp": timestamp,
        "pipeline_name": pipeline_name,
        "git_commit": git_hash,
        "config_sha256": cfg_hash,
        "random_seed": seed,
        "duration_seconds": round(duration_seconds, 2) if duration_seconds is not None else None,
        "notes": notes,
        "metrics": metrics,
    }

    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    logger.info(f"Recorded pipeline run [{pipeline_name}] (commit: {git_hash[:8]}) to {p}")
    return record
