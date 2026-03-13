"""Unit tests for reproducibility utilities."""

from __future__ import annotations

import random
from pathlib import Path
from unittest.mock import patch

import pytest

from edge_llm_forge.config import TrainingConfig
from edge_llm_forge.training.reproducibility import (
    get_training_fingerprint,
    hash_config,
    hash_dataset,
    set_seed,
)


def test_set_seed_random():
    """Test set_seed produces deterministic random numbers."""
    set_seed(42)
    values1 = [random.random() for _ in range(5)]

    set_seed(42)
    values2 = [random.random() for _ in range(5)]

    assert values1 == values2


def test_set_seed_numpy():
    """Test set_seed with numpy."""
    try:
        import numpy as np

        set_seed(42)
        values1 = [np.random.random() for _ in range(5)]

        set_seed(42)
        values2 = [np.random.random() for _ in range(5)]

        assert all(v1 == v2 for v1, v2 in zip(values1, values2))
    except ImportError:
        pytest.skip("numpy not available")


def test_set_seed_torch():
    """Test set_seed with torch."""
    try:
        import torch

        set_seed(42)
        values1 = [torch.rand(1).item() for _ in range(5)]

        set_seed(42)
        values2 = [torch.rand(1).item() for _ in range(5)]

        assert all(abs(v1 - v2) < 1e-6 for v1, v2 in zip(values1, values2))
    except ImportError:
        pytest.skip("torch not available")


def test_set_seed_different_seeds():
    """Test different seeds produce different results."""
    set_seed(42)
    values1 = [random.random() for _ in range(5)]

    set_seed(123)
    values2 = [random.random() for _ in range(5)]

    assert values1 != values2


def test_hash_config_deterministic(sample_training_config):
    """Test hash_config is deterministic."""
    hash1 = hash_config(sample_training_config)
    hash2 = hash_config(sample_training_config)

    assert hash1 == hash2
    assert isinstance(hash1, str)
    assert len(hash1) == 16


def test_hash_config_different_configs():
    """Test different configs produce different hashes."""
    config1 = TrainingConfig(model_name="model1", num_epochs=3)
    config2 = TrainingConfig(model_name="model2", num_epochs=3)

    hash1 = hash_config(config1)
    hash2 = hash_config(config2)

    assert hash1 != hash2


def test_hash_config_same_values():
    """Test same config values produce same hash."""
    config1 = TrainingConfig(
        model_name="Qwen/Qwen2-0.5B",
        num_epochs=3,
        batch_size=4,
    )
    config2 = TrainingConfig(
        model_name="Qwen/Qwen2-0.5B",
        num_epochs=3,
        batch_size=4,
    )

    hash1 = hash_config(config1)
    hash2 = hash_config(config2)

    assert hash1 == hash2


def test_hash_dataset_deterministic():
    """Test hash_dataset is deterministic."""
    data = [
        {"instruction": "task1", "output": "response1"},
        {"instruction": "task2", "output": "response2"},
    ]

    hash1 = hash_dataset(data)
    hash2 = hash_dataset(data)

    assert hash1 == hash2
    assert isinstance(hash1, str)
    assert len(hash1) == 16


def test_hash_dataset_different_data():
    """Test different datasets produce different hashes."""
    data1 = [{"instruction": "task1", "output": "response1"}]
    data2 = [{"instruction": "task2", "output": "response2"}]

    hash1 = hash_dataset(data1)
    hash2 = hash_dataset(data2)

    assert hash1 != hash2


def test_hash_dataset_order_matters():
    """Test dataset order affects hash."""
    data1 = [
        {"instruction": "task1", "output": "response1"},
        {"instruction": "task2", "output": "response2"},
    ]
    data2 = [
        {"instruction": "task2", "output": "response2"},
        {"instruction": "task1", "output": "response1"},
    ]

    hash1 = hash_dataset(data1)
    hash2 = hash_dataset(data2)

    # Hashes should be different because order matters
    assert hash1 != hash2


def test_get_training_fingerprint(sample_training_config):
    """Test training fingerprint generation."""
    dataset_hash = "abcd1234ef567890"

    fingerprint = get_training_fingerprint(sample_training_config, dataset_hash)

    assert isinstance(fingerprint, str)
    assert "-" in fingerprint
    assert fingerprint.endswith("abcd1234")


def test_get_training_fingerprint_deterministic(sample_training_config):
    """Test fingerprint is deterministic."""
    dataset_hash = "abcd1234ef567890"

    fp1 = get_training_fingerprint(sample_training_config, dataset_hash)
    fp2 = get_training_fingerprint(sample_training_config, dataset_hash)

    assert fp1 == fp2


def test_get_training_fingerprint_different_config():
    """Test different configs produce different fingerprints."""
    config1 = TrainingConfig(model_name="model1")
    config2 = TrainingConfig(model_name="model2")
    dataset_hash = "abcd1234ef567890"

    fp1 = get_training_fingerprint(config1, dataset_hash)
    fp2 = get_training_fingerprint(config2, dataset_hash)

    assert fp1 != fp2


def test_get_training_fingerprint_different_dataset(sample_training_config):
    """Test different datasets produce different fingerprints."""
    fp1 = get_training_fingerprint(sample_training_config, "hash1234")
    fp2 = get_training_fingerprint(sample_training_config, "hash5678")

    assert fp1 != fp2
