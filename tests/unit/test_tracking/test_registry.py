"""Tests for model registry."""

from __future__ import annotations

from pathlib import Path

import pytest

from edge_llm_forge.config import TrackingConfig
from edge_llm_forge.tracking import ModelInfo, ModelMetadata, ModelRegistry


@pytest.fixture
def model_metadata() -> ModelMetadata:
    """Sample model metadata that passes quality gates."""
    return ModelMetadata(
        name="qwen2-05b",
        version="v1.0",
        size_mb=245.5,
        latency_ms=120.0,
        safety_score=0.95,
        param_count=500_000_000,
        tags={"golden_set_rouge": "0.45"},
    )


def test_check_quality_gates_pass(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata
):
    """Test quality gates pass with valid metadata."""
    registry = ModelRegistry(sample_tracking_config)
    passed, failures = registry.check_quality_gates(model_metadata)

    assert passed is True
    assert len(failures) == 0


def test_check_quality_gates_fail_latency(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata
):
    """Test quality gates fail on high latency."""
    model_metadata.latency_ms = 600.0  # exceeds 500ms threshold

    registry = ModelRegistry(sample_tracking_config)
    passed, failures = registry.check_quality_gates(model_metadata)

    assert passed is False
    assert len(failures) == 1
    assert "Latency" in failures[0]
    assert "600" in failures[0]


def test_check_quality_gates_fail_size(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata
):
    """Test quality gates fail on large size."""
    model_metadata.size_mb = 2048.0  # exceeds 1024MB threshold

    registry = ModelRegistry(sample_tracking_config)
    passed, failures = registry.check_quality_gates(model_metadata)

    assert passed is False
    assert len(failures) == 1
    assert "Size" in failures[0]
    assert "2048" in failures[0]


def test_check_quality_gates_fail_safety(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata
):
    """Test quality gates fail on low safety score."""
    model_metadata.safety_score = 0.5  # below 0.8 threshold

    registry = ModelRegistry(sample_tracking_config)
    passed, failures = registry.check_quality_gates(model_metadata)

    assert passed is False
    assert len(failures) == 1
    assert "Safety score" in failures[0]
    assert "0.5" in failures[0]


def test_check_quality_gates_fail_rouge(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata
):
    """Test quality gates fail on low ROUGE score."""
    model_metadata.tags = {"golden_set_rouge": "0.2"}  # below 0.3 threshold

    registry = ModelRegistry(sample_tracking_config)
    passed, failures = registry.check_quality_gates(model_metadata)

    assert passed is False
    assert len(failures) == 1
    assert "ROUGE" in failures[0]


def test_check_quality_gates_multiple_failures(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata
):
    """Test multiple quality gate failures."""
    model_metadata.latency_ms = 600.0
    model_metadata.size_mb = 2048.0
    model_metadata.safety_score = 0.5

    registry = ModelRegistry(sample_tracking_config)
    passed, failures = registry.check_quality_gates(model_metadata)

    assert passed is False
    assert len(failures) == 3


def test_register_model_success(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata, tmp_path: Path
):
    """Test successful model registration."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    registry = ModelRegistry(sample_tracking_config)
    model_info = registry.register(model_dir, model_metadata)

    assert isinstance(model_info, ModelInfo)
    assert model_info.name == "qwen2-05b"
    assert model_info.version == "v1.0"
    assert model_info.passed_gates is True
    assert model_info.registered_at is not None
    assert str(model_dir) in model_info.path


def test_register_model_fails_quality_gates(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata, tmp_path: Path
):
    """Test model registration failure due to quality gates."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    model_metadata.latency_ms = 600.0  # exceeds threshold

    registry = ModelRegistry(sample_tracking_config)

    with pytest.raises(ValueError, match="failed quality gates"):
        registry.register(model_dir, model_metadata)


def test_register_model_path_not_found(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata
):
    """Test model registration with non-existent path."""
    registry = ModelRegistry(sample_tracking_config)

    with pytest.raises(FileNotFoundError):
        registry.register(Path("/non/existent/path"), model_metadata)


def test_get_model_latest_version(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata, tmp_path: Path
):
    """Test getting latest model version."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    registry = ModelRegistry(sample_tracking_config)

    # Register two versions
    model_metadata.version = "v1.0"
    registry.register(model_dir, model_metadata)

    model_metadata.version = "v2.0"
    registry.register(model_dir, model_metadata)

    # Get latest (should be v2.0)
    model_info = registry.get_model("qwen2-05b")
    assert model_info is not None
    assert model_info.version == "v2.0"


def test_get_model_specific_version(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata, tmp_path: Path
):
    """Test getting specific model version."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    registry = ModelRegistry(sample_tracking_config)

    # Register two versions
    model_metadata.version = "v1.0"
    registry.register(model_dir, model_metadata)

    model_metadata.version = "v2.0"
    registry.register(model_dir, model_metadata)

    # Get specific version
    model_info = registry.get_model("qwen2-05b", version="v1.0")
    assert model_info is not None
    assert model_info.version == "v1.0"


def test_get_model_not_found(sample_tracking_config: TrackingConfig):
    """Test getting non-existent model."""
    registry = ModelRegistry(sample_tracking_config)
    model_info = registry.get_model("non-existent-model")
    assert model_info is None


def test_get_model_version_not_found(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata, tmp_path: Path
):
    """Test getting non-existent version."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    registry = ModelRegistry(sample_tracking_config)
    registry.register(model_dir, model_metadata)

    model_info = registry.get_model("qwen2-05b", version="v99.0")
    assert model_info is None


def test_list_models_empty(sample_tracking_config: TrackingConfig):
    """Test listing models when registry is empty."""
    registry = ModelRegistry(sample_tracking_config)
    models = registry.list_models()
    assert len(models) == 0


def test_list_models_multiple(
    sample_tracking_config: TrackingConfig, model_metadata: ModelMetadata, tmp_path: Path
):
    """Test listing multiple models."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    registry = ModelRegistry(sample_tracking_config)

    # Register multiple models and versions
    model_metadata.name = "model-a"
    model_metadata.version = "v1.0"
    registry.register(model_dir, model_metadata)

    model_metadata.name = "model-a"
    model_metadata.version = "v2.0"
    registry.register(model_dir, model_metadata)

    model_metadata.name = "model-b"
    model_metadata.version = "v1.0"
    registry.register(model_dir, model_metadata)

    models = registry.list_models()
    assert len(models) == 3

    names = [m.name for m in models]
    assert "model-a" in names
    assert "model-b" in names
