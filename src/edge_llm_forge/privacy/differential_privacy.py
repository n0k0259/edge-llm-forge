"""Differential privacy utilities for noise addition and DP-SGD configuration."""

from __future__ import annotations

import math


class DPUtils:
    """Utilities for differential privacy mechanisms."""

    @staticmethod
    def add_noise(
        data: list[float],
        epsilon: float,
        sensitivity: float = 1.0,
        mechanism: str = "laplace",
    ) -> list[float]:
        """Add calibrated noise to data using specified DP mechanism.

        Args:
            data: List of numeric values
            epsilon: Privacy parameter (smaller = more private = more noise)
            sensitivity: Global sensitivity of the query (default: 1.0)
            mechanism: Either "laplace" or "gaussian"

        Returns:
            List with noise added to each element
        """
        import numpy as np

        if mechanism == "laplace":
            # Laplace mechanism: scale = sensitivity / epsilon
            scale = sensitivity / epsilon
            noise = np.random.laplace(loc=0, scale=scale, size=len(data))
        elif mechanism == "gaussian":
            # Gaussian mechanism: scale = sensitivity * sqrt(2 * ln(1.25/delta)) / epsilon
            # Using standard delta = 1e-5
            delta = 1e-5
            scale = sensitivity * math.sqrt(2 * math.log(1.25 / delta)) / epsilon
            noise = np.random.normal(loc=0, scale=scale, size=len(data))
        else:
            raise ValueError(f"Unknown mechanism: {mechanism}. Use 'laplace' or 'gaussian'")

        # Add noise to data
        noisy_data = [float(val + n) for val, n in zip(data, noise)]
        return noisy_data

    @staticmethod
    def get_dp_sgd_config(
        epsilon: float,
        delta: float = 1e-5,
        max_grad_norm: float = 1.0,
        noise_multiplier: float | None = None,
    ) -> dict:
        """Generate configuration for DP-SGD training (compatible with Opacus).

        Args:
            epsilon: Privacy parameter (target epsilon)
            delta: Privacy parameter (failure probability, default: 1e-5)
            max_grad_norm: Gradient clipping threshold (default: 1.0)
            noise_multiplier: If None, estimated from epsilon/delta

        Returns:
            Dictionary with DP-SGD configuration parameters
        """
        # If noise_multiplier not provided, estimate from epsilon and delta
        if noise_multiplier is None:
            # Approximate conversion: noise_multiplier ≈ sqrt(2 * ln(1.25/delta)) / epsilon
            noise_multiplier = math.sqrt(2 * math.log(1.25 / delta)) / epsilon

        return {
            "max_grad_norm": max_grad_norm,
            "noise_multiplier": noise_multiplier,
            "target_epsilon": epsilon,
            "target_delta": delta,
        }
