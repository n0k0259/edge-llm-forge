"""Tests for MLflow logger."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from edge_llm_forge.config import TrackingConfig
from edge_llm_forge.tracking.mlflow_logger import MLflowLogger


@pytest.fixture
def mock_mlflow_module():
    """Create a mock mlflow module and patch it into sys.modules."""
    mock_mlflow = MagicMock()
    mock_experiment = MagicMock()
    mock_experiment.experiment_id = "test-exp-id"
    mock_mlflow.get_experiment_by_name.return_value = mock_experiment
    mock_run = MagicMock()
    mock_mlflow.start_run.return_value = mock_run
    return mock_mlflow


def test_mlflow_logger_context_manager(sample_tracking_config, mock_mlflow_module):
    with patch.dict("sys.modules", {"mlflow": mock_mlflow_module}):
        with MLflowLogger(sample_tracking_config) as logger:
            assert logger._mlflow is not None
            assert logger._run is not None

    mock_mlflow_module.set_tracking_uri.assert_called_once()
    mock_mlflow_module.get_experiment_by_name.assert_called_once()
    mock_mlflow_module.start_run.assert_called_once()
    mock_mlflow_module.end_run.assert_called_once()


def test_mlflow_logger_experiment_creation(sample_tracking_config, mock_mlflow_module):
    mock_mlflow_module.get_experiment_by_name.return_value = None
    mock_mlflow_module.create_experiment.return_value = "new-exp-id"

    with patch.dict("sys.modules", {"mlflow": mock_mlflow_module}):
        with MLflowLogger(sample_tracking_config):
            pass

    mock_mlflow_module.create_experiment.assert_called_once_with(sample_tracking_config.experiment_name)
    mock_mlflow_module.set_experiment.assert_called_once_with(experiment_id="new-exp-id")


def test_mlflow_logger_log_params(sample_tracking_config, mock_mlflow_module):
    params = {"learning_rate": 0.001, "batch_size": 4}
    with patch.dict("sys.modules", {"mlflow": mock_mlflow_module}):
        with MLflowLogger(sample_tracking_config) as logger:
            logger.log_params(params)
    mock_mlflow_module.log_params.assert_called_once_with(params)


def test_mlflow_logger_log_metrics(sample_tracking_config, mock_mlflow_module):
    metrics = {"loss": 0.5, "accuracy": 0.9}
    with patch.dict("sys.modules", {"mlflow": mock_mlflow_module}):
        with MLflowLogger(sample_tracking_config) as logger:
            logger.log_metrics(metrics)
            logger.log_metrics(metrics, step=10)
    assert mock_mlflow_module.log_metrics.call_count == 2


def test_mlflow_logger_log_artifact(sample_tracking_config, mock_mlflow_module, tmp_path):
    test_file = tmp_path / "test_artifact.txt"
    test_file.write_text("test content")
    with patch.dict("sys.modules", {"mlflow": mock_mlflow_module}):
        with MLflowLogger(sample_tracking_config) as logger:
            logger.log_artifact(test_file)
    mock_mlflow_module.log_artifact.assert_called_once_with(str(test_file))


def test_mlflow_logger_log_artifact_not_found(sample_tracking_config, mock_mlflow_module):
    with patch.dict("sys.modules", {"mlflow": mock_mlflow_module}):
        with MLflowLogger(sample_tracking_config) as logger:
            with pytest.raises(FileNotFoundError):
                logger.log_artifact(Path("/non/existent/file.txt"))


def test_mlflow_logger_log_model(sample_tracking_config, mock_mlflow_module, tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    metadata = {"size_mb": 245.5, "latency_ms": 120.0}

    with patch.dict("sys.modules", {"mlflow": mock_mlflow_module}):
        with MLflowLogger(sample_tracking_config) as logger:
            logger.log_model(model_dir, metadata)

    mock_mlflow_module.log_params.assert_called_once()
    params = mock_mlflow_module.log_params.call_args[0][0]
    assert params["model_size_mb"] == 245.5
    assert params["model_latency_ms"] == 120.0
    mock_mlflow_module.log_artifacts.assert_called_once_with(str(model_dir), artifact_path="model")


def test_mlflow_logger_without_context_manager(sample_tracking_config):
    logger = MLflowLogger(sample_tracking_config)
    with pytest.raises(RuntimeError, match="not initialized"):
        logger.log_params({"test": 1})
    with pytest.raises(RuntimeError, match="not initialized"):
        logger.log_metrics({"test": 1.0})
    with pytest.raises(RuntimeError, match="not initialized"):
        logger.log_artifact(Path("test.txt"))


def test_mlflow_logger_import_error(sample_tracking_config):
    with patch.dict("sys.modules", {"mlflow": None}):
        with pytest.raises(ImportError, match="mlflow is required"):
            with MLflowLogger(sample_tracking_config):
                pass
