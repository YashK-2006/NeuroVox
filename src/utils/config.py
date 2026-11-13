"""Configuration loader utility for NeuroVox."""
from pathlib import Path
from typing import Any, Dict
import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load and parse the project YAML configuration.

    Parameters
    ----------
    config_path : Path, optional
        Path to config.yaml (defaults to project root config.yaml)

    Returns
    -------
    Dict[str, Any]
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found at {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config
