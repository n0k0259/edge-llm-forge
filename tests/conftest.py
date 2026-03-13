"""Shared test fixtures for edge-llm-forge."""

from __future__ import annotations

from pathlib import Path

import pytest

from edge_llm_forge.config import (
    DatasetConfig,
    EvalConfig,
    ForgeConfig,
    LoRAConfig,
    PrivacyConfig,
    TrackingConfig,
    TrainingConfig,
)


@pytest.fixture
def tmp_output(tmp_path: Path) -> Path:
    """Temporary output directory for test artifacts."""
    out = tmp_path / "output"
    out.mkdir()
    return out


@pytest.fixture
def sample_privacy_config() -> PrivacyConfig:
    return PrivacyConfig(
        hmac_secret="test-secret-key",
        audit_log_path=Path("/tmp/test_audit.jsonl"),
    )


@pytest.fixture
def sample_dataset_config(tmp_output: Path) -> DatasetConfig:
    return DatasetConfig(
        samples_per_domain=5,
        preference_pairs_per_sample=1,
        output_dir=tmp_output / "datasets",
    )


@pytest.fixture
def sample_training_config(tmp_output: Path) -> TrainingConfig:
    return TrainingConfig(
        model_name="Qwen/Qwen2-0.5B",
        output_dir=tmp_output / "models",
        num_epochs=1,
        batch_size=2,
        max_seq_length=128,
        use_cpu=True,
        lora=LoRAConfig(r=4, lora_alpha=8),
    )


@pytest.fixture
def sample_eval_config(tmp_output: Path) -> EvalConfig:
    return EvalConfig(
        model_path=tmp_output / "models" / "test",
        golden_set_path=Path("tests/fixtures/golden_set.jsonl"),
        latency_num_samples=5,
        latency_warmup=1,
        output_dir=tmp_output / "eval",
    )


@pytest.fixture
def sample_tracking_config(tmp_output: Path) -> TrackingConfig:
    return TrackingConfig(
        mlflow_tracking_uri=f"sqlite:///{tmp_output}/mlflow.db",
        experiment_name="test-experiment",
    )


@pytest.fixture
def sample_forge_config(
    sample_privacy_config: PrivacyConfig,
    sample_dataset_config: DatasetConfig,
    sample_training_config: TrainingConfig,
    sample_eval_config: EvalConfig,
    sample_tracking_config: TrackingConfig,
) -> ForgeConfig:
    return ForgeConfig(
        privacy=sample_privacy_config,
        dataset=sample_dataset_config,
        training=sample_training_config,
        evaluation=sample_eval_config,
        tracking=sample_tracking_config,
    )


# --- Sample texts for privacy testing ---

SAMPLE_TEXTS = [
    "Hi, my name is John Smith and my email is john@example.com",
    "Navigate to 123 Main Street, Munich, Germany",
    "Call +49 170 1234567 when you arrive at the office",
    "Set temperature to 22 degrees in the cabin",
    "Play the playlist shared by Sarah Johnson",
]

AUTOMOTIVE_CONVERSATIONS = [
    {
        "instruction": "Navigate to the nearest gas station",
        "input": "",
        "output": "I found 3 gas stations nearby. The closest is Shell at 0.5 km. Shall I set it as your destination?",
    },
    {
        "instruction": "What is the current tire pressure?",
        "input": "",
        "output": "All tires are within normal range: FL: 2.3 bar, FR: 2.3 bar, RL: 2.5 bar, RR: 2.5 bar.",
    },
    {
        "instruction": "Set the temperature to 22 degrees",
        "input": "",
        "output": "Climate control set to 22°C. The cabin will reach the target temperature in approximately 3 minutes.",
    },
    {
        "instruction": "Play my driving playlist",
        "input": "",
        "output": "Now playing your 'Driving Playlist' from Spotify. 47 songs, starting with 'Highway Star' by Deep Purple.",
    },
    {
        "instruction": "How much fuel do I have left?",
        "input": "",
        "output": "You have 45 liters remaining, which gives you an estimated range of 520 km based on your current driving style.",
    },
]


@pytest.fixture
def sample_texts() -> list[str]:
    return SAMPLE_TEXTS.copy()


@pytest.fixture
def automotive_conversations() -> list[dict[str, str]]:
    return [c.copy() for c in AUTOMOTIVE_CONVERSATIONS]
