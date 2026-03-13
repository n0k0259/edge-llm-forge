"""Unit tests for evaluation suite."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from edge_llm_forge.config import EvalConfig
from edge_llm_forge.evaluation.suite import EvalReport, EvalSuite


def test_eval_report_dataclass():
    report = EvalReport(
        model_path="/path/to/model",
        timestamp="2024-01-01T00:00:00",
        latency={"mean_ms": 100.0},
        memory={"peak_mb": 512.0},
    )
    assert report.model_path == "/path/to/model"
    assert report.latency["mean_ms"] == 100.0
    assert report.memory["peak_mb"] == 512.0


def test_eval_suite_init(sample_eval_config):
    suite = EvalSuite(sample_eval_config)
    assert suite.config == sample_eval_config


def test_run_all_basic(sample_eval_config, tmp_output):
    """Test run_all produces a report with latency and memory."""
    model_path = tmp_output / "model"
    suite = EvalSuite(sample_eval_config)
    report = suite.run_all(model_path)

    assert isinstance(report, EvalReport)
    assert report.model_path == str(model_path)
    # Latency and memory should be populated (even if just with results from the default generate_fn)
    assert report.latency is not None
    assert report.memory is not None


def test_run_all_with_predictions(sample_eval_config, tmp_output):
    """Test run_all with predictions triggers hallucination, safety, golden_set."""
    model_path = tmp_output / "model"
    predictions = ["The car is parked", "Temperature set to 22"]
    references = ["The car is parked", "Temperature set to 22"]

    suite = EvalSuite(sample_eval_config)
    report = suite.run_all(model_path, predictions=predictions, references=references)

    assert report.hallucination is not None
    assert report.safety is not None
    assert report.golden_set is not None


def test_save_report(sample_eval_config, tmp_output):
    report = EvalReport(
        model_path="/path/to/model",
        timestamp="2024-01-01T00:00:00",
        latency={"mean_ms": 100.0},
    )
    suite = EvalSuite(sample_eval_config)
    output_path = suite.save_report(report, tmp_output)

    assert output_path.exists()
    assert output_path.suffix == ".json"

    with open(output_path) as f:
        loaded = json.load(f)
    assert loaded["model_path"] == "/path/to/model"
    assert loaded["latency"]["mean_ms"] == 100.0


def test_save_report_creates_directory(sample_eval_config, tmp_output):
    report = EvalReport(model_path="/path/to/model", timestamp="2024-01-01T00:00:00")
    output_dir = tmp_output / "nested" / "eval_reports"
    suite = EvalSuite(sample_eval_config)
    output_path = suite.save_report(report, output_dir)
    assert output_dir.exists()
    assert output_path.exists()
