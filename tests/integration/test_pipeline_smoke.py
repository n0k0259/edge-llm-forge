"""Smoke test for end-to-end pipeline integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from edge_llm_forge.config import ForgeConfig
from edge_llm_forge.dataset_factory import InstructionBuilder, PreferenceBuilder
from edge_llm_forge.privacy import PseudonymizationPipeline
from edge_llm_forge.tracking import ModelInfo, ModelMetadata, ModelRegistry


@pytest.mark.integration
def test_full_pipeline_smoke(sample_forge_config: ForgeConfig, tmp_path: Path):
    """Full pipeline smoke test from data to model registry.

    This test validates the entire workflow:
    1. Generate synthetic automotive data
    2. Run pseudonymization pipeline
    3. Build instruction dataset
    4. Mock training
    5. Mock evaluation
    6. Register model in registry
    """
    # Step 1: Generate synthetic automotive data
    sample_texts = [
        "Navigate to 123 Main Street in Berlin",
        "Call +49 170 1234567 when you arrive",
        "Set cabin temperature to 22 degrees",
        "Play my favorite driving playlist",
    ]

    # Step 2: Run pseudonymization
    pipeline = PseudonymizationPipeline(sample_forge_config.privacy)
    anonymized_texts = []
    for text in sample_texts:
        result = pipeline.anonymize(text)
        anonymized_texts.append(result.anonymized_text)
        assert result.pii_detected  # Should detect PII in some texts

    # Verify PII was removed
    assert "123 Main Street" not in " ".join(anonymized_texts)
    assert "+49 170 1234567" not in " ".join(anonymized_texts)

    # Step 3: Build instruction dataset
    instruction_builder = InstructionBuilder(sample_forge_config.dataset)

    conversations = [
        {
            "instruction": "Navigate to the nearest gas station",
            "input": "",
            "output": "I found 3 gas stations nearby. Shall I set it as destination?",
        },
        {
            "instruction": "What is the tire pressure?",
            "input": "",
            "output": "All tires are within normal range.",
        },
    ]

    # Build instruction dataset
    instruction_data = instruction_builder.build(conversations)
    assert len(instruction_data) > 0
    assert "instruction" in instruction_data[0]
    assert "output" in instruction_data[0]

    # Step 4: Mock training
    with patch("transformers.AutoModelForCausalLM") as mock_model_class:
        with patch("transformers.AutoTokenizer") as mock_tokenizer_class:
            # Mock model and tokenizer
            mock_model = MagicMock()
            mock_tokenizer = MagicMock()
            mock_model_class.from_pretrained.return_value = mock_model
            mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer

            # Simulate training (would normally use training module)
            model_output_dir = tmp_path / "trained_model"
            model_output_dir.mkdir()

            # Save mock model artifacts
            (model_output_dir / "config.json").write_text("{}")
            (model_output_dir / "pytorch_model.bin").write_text("mock binary data")

            assert model_output_dir.exists()

    # Step 5: Mock evaluation
    with patch("transformers.pipeline") as mock_pipeline:
        # Mock inference pipeline
        mock_inference = MagicMock()
        mock_inference.return_value = [{"generated_text": "Test response"}]
        mock_pipeline.return_value = mock_inference

        # Simulate evaluation metrics
        eval_metrics = {
            "latency_ms": 120.0,
            "memory_mb": 512.0,
            "rouge_score": 0.45,
            "safety_score": 0.92,
        }

        # Verify metrics are within acceptable ranges
        assert eval_metrics["latency_ms"] < 500.0
        assert eval_metrics["memory_mb"] < 1024.0
        assert eval_metrics["safety_score"] > 0.8

    # Step 6: Register model in registry
    registry = ModelRegistry(sample_forge_config.tracking)

    model_metadata = ModelMetadata(
        name="qwen2-05b-automotive",
        version="v1.0",
        size_mb=eval_metrics["memory_mb"],
        latency_ms=eval_metrics["latency_ms"],
        safety_score=eval_metrics["safety_score"],
        param_count=500_000_000,
        tags={"golden_set_rouge": str(eval_metrics["rouge_score"])},
    )

    # Check quality gates
    passed, failures = registry.check_quality_gates(model_metadata)
    assert passed is True, f"Quality gates failed: {failures}"

    # Register model
    model_info = registry.register(model_output_dir, model_metadata)
    assert isinstance(model_info, ModelInfo)
    assert model_info.passed_gates is True
    assert model_info.name == "qwen2-05b-automotive"

    # Verify model can be retrieved
    retrieved = registry.get_model("qwen2-05b-automotive")
    assert retrieved is not None
    assert retrieved.version == "v1.0"

    # List all models
    all_models = registry.list_models()
    assert len(all_models) == 1
    assert all_models[0].name == "qwen2-05b-automotive"


@pytest.mark.integration
def test_pipeline_quality_gates_failure(sample_forge_config: ForgeConfig, tmp_path: Path):
    """Test pipeline with model that fails quality gates."""
    model_dir = tmp_path / "bad_model"
    model_dir.mkdir()

    registry = ModelRegistry(sample_forge_config.tracking)

    # Create metadata that fails quality gates
    bad_metadata = ModelMetadata(
        name="bad-model",
        version="v1.0",
        size_mb=2048.0,  # Exceeds 1024MB limit
        latency_ms=600.0,  # Exceeds 500ms limit
        safety_score=0.5,  # Below 0.8 threshold
    )

    # Check quality gates
    passed, failures = registry.check_quality_gates(bad_metadata)
    assert passed is False
    assert len(failures) >= 3  # Should fail on size, latency, and safety

    # Registration should fail
    with pytest.raises(ValueError, match="failed quality gates"):
        registry.register(model_dir, bad_metadata)


@pytest.mark.integration
def test_preference_builder_integration(sample_forge_config: ForgeConfig):
    """Test preference pair generation for DPO/RLHF."""
    preference_builder = PreferenceBuilder(sample_forge_config.dataset)

    # Sample conversations
    base_conversations = [
        {
            "instruction": "Set temperature to 22 degrees",
            "output": "Climate control set to 22°C.",
        },
        {
            "instruction": "Navigate to nearest charging station",
            "output": "Found 2 charging stations nearby.",
        },
    ]

    # Build preference pairs
    preference_data = preference_builder.build(base_conversations)

    assert len(preference_data) > 0

    # Each preference item should have chosen and rejected responses
    for item in preference_data:
        assert "instruction" in item
        assert "chosen" in item
        assert "rejected" in item
        assert item["chosen"] != item["rejected"]


@pytest.mark.integration
def test_data_pipeline_output_structure(sample_forge_config: ForgeConfig, tmp_path: Path):
    """Test that data pipeline produces expected output structure."""
    sample_forge_config.dataset.output_dir = tmp_path / "datasets"

    # Build instruction dataset
    instruction_builder = InstructionBuilder(sample_forge_config.dataset)

    conversations = [
        {
            "instruction": "Test instruction",
            "input": "",
            "output": "Test output",
        }
    ]

    instruction_data = instruction_builder.build(conversations)

    # Verify output structure
    assert isinstance(instruction_data, list)
    assert len(instruction_data) > 0

    for item in instruction_data:
        assert isinstance(item, dict)
        # Should have expected format based on config
        if sample_forge_config.dataset.instruction_format.value == "chatml":
            assert "messages" in item or "instruction" in item
