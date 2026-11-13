"""Unit tests for Phase E engineering, ONNX edge runtime, and pipeline run logging."""
from pathlib import Path
import tempfile
import numpy as np
import pytest

from src.utils.run_log import get_config_hash, get_git_commit_hash, log_pipeline_run


def test_git_and_config_hashes():
    """Verify git commit and config SHA256 extraction."""
    git_hash = get_git_commit_hash()
    assert isinstance(git_hash, str)
    assert len(git_hash) > 0

    cfg_hash = get_config_hash("config.yaml")
    assert isinstance(cfg_hash, str)
    assert len(cfg_hash) == 64  # SHA256 hex digest length


def test_pipeline_run_logger():
    """Verify run logging appends valid JSON Lines records."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        log_path = Path(tmp_dir) / "test_run_log.jsonl"
        metrics = {"mae": 2.809, "auroc": 0.5446}

        rec = log_pipeline_run(
            pipeline_name="unit_test_pipeline",
            metrics=metrics,
            seed=42,
            duration_seconds=1.23,
            notes="Testing run logging facility",
            log_path=log_path,
        )

        assert rec["pipeline_name"] == "unit_test_pipeline"
        assert rec["metrics"]["mae"] == 2.809
        assert log_path.is_file()

        lines = log_path.read_text().strip().splitlines()
        assert len(lines) == 1
        import json
        parsed = json.loads(lines[0])
        assert parsed["pipeline_name"] == "unit_test_pipeline"
        assert parsed["random_seed"] == 42


def test_onnx_model_inference():
    """Verify ONNX model artifact loads and computes valid numerical predictions."""
    onnx_path = Path("artifacts/progression_model.onnx")
    if not onnx_path.is_file():
        pytest.skip("ONNX model artifact not found. Run scripts/benchmark_onnx.py first.")

    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    n_features = session.get_inputs()[0].shape[1]

    dummy_input = np.zeros((2, n_features), dtype=np.float32)
    preds = session.run([output_name], {input_name: dummy_input})[0]

    assert len(preds) == 2
    assert not np.isnan(preds).any()
