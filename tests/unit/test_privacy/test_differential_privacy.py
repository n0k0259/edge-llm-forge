"""Tests for differential privacy utilities."""

from __future__ import annotations

import math

import pytest

from edge_llm_forge.privacy.differential_privacy import DPUtils


def test_add_noise_laplace_changes_data():
    """Test add_noise with Laplace mechanism changes data."""
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    epsilon = 1.0

    noisy_data = DPUtils.add_noise(data, epsilon, mechanism="laplace")

    # Output should differ from input
    assert noisy_data != data
    assert len(noisy_data) == len(data)
    # Values should be numeric
    assert all(isinstance(x, float) for x in noisy_data)


def test_add_noise_laplace_mean_close_to_original():
    """Test Laplace noise has mean close to original for large sample."""
    # Use large sample to test distribution
    data = [10.0] * 1000
    epsilon = 1.0

    noisy_data = DPUtils.add_noise(data, epsilon, mechanism="laplace")

    # Mean should be close to original (within 1 for large sample)
    mean_diff = abs(sum(noisy_data) / len(noisy_data) - 10.0)
    assert mean_diff < 1.0


def test_add_noise_gaussian_changes_data():
    """Test add_noise with Gaussian mechanism changes data."""
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    epsilon = 1.0

    noisy_data = DPUtils.add_noise(data, epsilon, mechanism="gaussian")

    # Output should differ from input
    assert noisy_data != data
    assert len(noisy_data) == len(data)
    assert all(isinstance(x, float) for x in noisy_data)


def test_add_noise_gaussian_mean_close_to_original():
    """Test Gaussian noise has mean close to original for large sample."""
    data = [10.0] * 1000
    epsilon = 1.0

    noisy_data = DPUtils.add_noise(data, epsilon, mechanism="gaussian")

    # Mean should be close to original
    mean_diff = abs(sum(noisy_data) / len(noisy_data) - 10.0)
    assert mean_diff < 1.0


def test_add_noise_smaller_epsilon_more_noise():
    """Test smaller epsilon produces more noise."""
    data = [5.0] * 100

    # High epsilon = less noise
    noisy_high_eps = DPUtils.add_noise(data, epsilon=10.0, mechanism="laplace")
    variance_high = sum((x - 5.0) ** 2 for x in noisy_high_eps) / len(noisy_high_eps)

    # Low epsilon = more noise
    noisy_low_eps = DPUtils.add_noise(data, epsilon=0.1, mechanism="laplace")
    variance_low = sum((x - 5.0) ** 2 for x in noisy_low_eps) / len(noisy_low_eps)

    # Lower epsilon should have higher variance
    assert variance_low > variance_high


def test_add_noise_sensitivity_scales_noise():
    """Test sensitivity parameter scales noise appropriately."""
    data = [5.0] * 100
    epsilon = 1.0

    # Low sensitivity
    noisy_low_sens = DPUtils.add_noise(data, epsilon, sensitivity=0.1, mechanism="laplace")
    variance_low = sum((x - 5.0) ** 2 for x in noisy_low_sens) / len(noisy_low_sens)

    # High sensitivity
    noisy_high_sens = DPUtils.add_noise(data, epsilon, sensitivity=10.0, mechanism="laplace")
    variance_high = sum((x - 5.0) ** 2 for x in noisy_high_sens) / len(noisy_high_sens)

    # Higher sensitivity should have higher variance
    assert variance_high > variance_low


def test_add_noise_invalid_mechanism_raises_error():
    """Test invalid mechanism raises ValueError."""
    data = [1.0, 2.0, 3.0]

    with pytest.raises(ValueError, match="Unknown mechanism"):
        DPUtils.add_noise(data, epsilon=1.0, mechanism="invalid")


def test_get_dp_sgd_config_returns_expected_keys():
    """Test get_dp_sgd_config returns required Opacus keys."""
    config = DPUtils.get_dp_sgd_config(epsilon=1.0, delta=1e-5)

    # Check all required keys present
    assert "max_grad_norm" in config
    assert "noise_multiplier" in config
    assert "target_epsilon" in config
    assert "target_delta" in config

    # Check values
    assert config["target_epsilon"] == 1.0
    assert config["target_delta"] == 1e-5
    assert config["max_grad_norm"] == 1.0
    assert isinstance(config["noise_multiplier"], float)


def test_get_dp_sgd_config_with_custom_grad_norm():
    """Test get_dp_sgd_config respects custom max_grad_norm."""
    config = DPUtils.get_dp_sgd_config(epsilon=1.0, max_grad_norm=5.0)

    assert config["max_grad_norm"] == 5.0


def test_get_dp_sgd_config_with_custom_noise_multiplier():
    """Test get_dp_sgd_config respects provided noise_multiplier."""
    config = DPUtils.get_dp_sgd_config(epsilon=1.0, noise_multiplier=2.5)

    assert config["noise_multiplier"] == 2.5


def test_get_dp_sgd_config_estimates_noise_multiplier_when_not_provided():
    """Test get_dp_sgd_config estimates noise_multiplier from epsilon/delta."""
    epsilon = 1.0
    delta = 1e-5

    config = DPUtils.get_dp_sgd_config(epsilon=epsilon, delta=delta)

    # Verify estimation formula
    expected = math.sqrt(2 * math.log(1.25 / delta)) / epsilon
    assert abs(config["noise_multiplier"] - expected) < 1e-6


def test_get_dp_sgd_config_smaller_epsilon_larger_noise():
    """Test smaller epsilon results in larger noise multiplier."""
    config_high_eps = DPUtils.get_dp_sgd_config(epsilon=10.0)
    config_low_eps = DPUtils.get_dp_sgd_config(epsilon=0.1)

    # Smaller epsilon should have larger noise multiplier
    assert config_low_eps["noise_multiplier"] > config_high_eps["noise_multiplier"]


def test_add_noise_empty_list():
    """Test add_noise with empty list."""
    noisy = DPUtils.add_noise([], epsilon=1.0)
    assert noisy == []


def test_add_noise_single_value():
    """Test add_noise with single value."""
    data = [5.0]
    noisy = DPUtils.add_noise(data, epsilon=1.0)

    assert len(noisy) == 1
    assert isinstance(noisy[0], float)
    # Should be different (with very high probability)
    assert noisy[0] != 5.0


def test_add_noise_preserves_length():
    """Test add_noise preserves data length."""
    for length in [1, 10, 100]:
        data = [1.0] * length
        noisy = DPUtils.add_noise(data, epsilon=1.0)
        assert len(noisy) == length
