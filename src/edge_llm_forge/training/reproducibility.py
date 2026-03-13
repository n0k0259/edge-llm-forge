"""Reproducibility utilities for training."""

from __future__ import annotations

import hashlib
import json
import random

from ..config import TrainingConfig


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            # For deterministic behavior
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def hash_config(config: TrainingConfig) -> str:
    """Generate deterministic hash of training config.

    Args:
        config: Training configuration

    Returns:
        Short hash string (16 chars) of config
    """
    # Serialize config to JSON with sorted keys
    config_json = json.dumps(
        config.model_dump(), sort_keys=True, default=str
    ).encode()

    # Generate SHA256 hash and return first 16 chars
    return hashlib.sha256(config_json).hexdigest()[:16]


def hash_dataset(data: list[dict]) -> str:
    """Generate deterministic hash of dataset.

    Args:
        data: List of training samples

    Returns:
        Short hash string (16 chars) of dataset
    """
    # Serialize dataset to JSON with sorted keys
    dataset_json = json.dumps(data, sort_keys=True, default=str).encode()

    # Generate SHA256 hash and return first 16 chars
    return hashlib.sha256(dataset_json).hexdigest()[:16]


def get_training_fingerprint(config: TrainingConfig, dataset_hash: str) -> str:
    """Generate unique fingerprint for a training run.

    Args:
        config: Training configuration
        dataset_hash: Hash of training dataset

    Returns:
        Unique fingerprint combining config and data hashes
    """
    config_hash = hash_config(config)
    return f"{config_hash}-{dataset_hash[:8]}"
