"""A/B comparison of model metrics with statistical testing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ComparisonResult:
    """Result of A/B comparison between two models."""

    winner: str  # "model_a", "model_b", or "no_significant_difference"
    metric_diffs: dict[str, float]  # metric_name -> (a - b)
    p_values: dict[str, float]
    confidence_intervals: dict[str, tuple[float, float]]


class ABComparator:
    """A/B comparison of models using statistical tests."""

    def __init__(self, significance: float = 0.05):
        """Initialize comparator.

        Args:
            significance: Significance level for statistical tests (default: 0.05)
        """
        self.significance = significance

    def compare(
        self,
        model_a_metrics: dict[str, list[float]],
        model_b_metrics: dict[str, list[float]],
    ) -> ComparisonResult:
        """Compare two models using statistical tests.

        Args:
            model_a_metrics: Dictionary of metric names to lists of values for model A
            model_b_metrics: Dictionary of metric names to lists of values for model B

        Returns:
            ComparisonResult with winner determination and statistics
        """
        # Ensure metrics have the same keys
        common_metrics = set(model_a_metrics.keys()) & set(model_b_metrics.keys())

        if not common_metrics:
            raise ValueError("No common metrics between model A and model B")

        metric_diffs: dict[str, float] = {}
        p_values: dict[str, float] = {}
        confidence_intervals: dict[str, tuple[float, float]] = {}
        wins_a = 0
        wins_b = 0

        for metric in common_metrics:
            a_vals = np.array(model_a_metrics[metric])
            b_vals = np.array(model_b_metrics[metric])

            # Compute mean difference
            diff = float(np.mean(a_vals) - np.mean(b_vals))
            metric_diffs[metric] = diff

            # Compute bootstrap confidence interval
            ci_low, ci_high = self.bootstrap_ci(
                a_vals.tolist(), b_vals.tolist(), n_bootstrap=1000, alpha=self.significance
            )
            confidence_intervals[metric] = (ci_low, ci_high)

            # Compute p-value using paired t-test (if same length) or independent t-test
            try:
                from scipy import stats

                if len(a_vals) == len(b_vals):
                    # Paired t-test
                    _, p_val = stats.ttest_rel(a_vals, b_vals)
                else:
                    # Independent t-test
                    _, p_val = stats.ttest_ind(a_vals, b_vals)
            except ImportError:
                raise ImportError(
                    "scipy is required for statistical testing. "
                    "Install with: pip install scipy"
                )

            p_values[metric] = float(p_val)

            # Determine winner for this metric
            if p_val < self.significance:
                if diff > 0:
                    wins_a += 1
                else:
                    wins_b += 1

        # Determine overall winner
        if wins_a > wins_b:
            winner = "model_a"
        elif wins_b > wins_a:
            winner = "model_b"
        else:
            winner = "no_significant_difference"

        return ComparisonResult(
            winner=winner,
            metric_diffs=metric_diffs,
            p_values=p_values,
            confidence_intervals=confidence_intervals,
        )

    @staticmethod
    def bootstrap_ci(
        a: list[float],
        b: list[float],
        n_bootstrap: int = 1000,
        alpha: float = 0.05,
    ) -> tuple[float, float]:
        """Compute bootstrap confidence interval for mean difference.

        Args:
            a: List of values for model A
            b: List of values for model B
            n_bootstrap: Number of bootstrap samples
            alpha: Significance level (e.g., 0.05 for 95% CI)

        Returns:
            Tuple of (lower_bound, upper_bound) for confidence interval
        """
        rng = np.random.RandomState(42)
        a_arr = np.array(a)
        b_arr = np.array(b)

        diffs = []
        for _ in range(n_bootstrap):
            # Resample with replacement
            a_sample = rng.choice(a_arr, size=len(a_arr), replace=True)
            b_sample = rng.choice(b_arr, size=len(b_arr), replace=True)

            # Compute mean difference
            diff = np.mean(a_sample) - np.mean(b_sample)
            diffs.append(diff)

        # Compute percentiles
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100

        ci_low = float(np.percentile(diffs, lower_percentile))
        ci_high = float(np.percentile(diffs, upper_percentile))

        return ci_low, ci_high
