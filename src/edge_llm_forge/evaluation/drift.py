"""Distribution drift detection using Kolmogorov-Smirnov test."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DriftResult:
    """Distribution drift detection result."""

    ks_statistic: float
    p_value: float
    is_drifted: bool
    significance_level: float


class DriftDetector:
    """Detect distribution drift using statistical tests."""

    def __init__(self, significance: float = 0.05):
        """Initialize drift detector.

        Args:
            significance: Significance level for drift detection (default 0.05)
        """
        self.significance = significance

    def detect(self, current: list[float], reference: list[float]) -> DriftResult:
        """Detect distribution drift between current and reference data.

        Uses Kolmogorov-Smirnov two-sample test to determine if the distributions
        are significantly different.

        Args:
            current: Current data distribution
            reference: Reference data distribution

        Returns:
            DriftResult with test statistics and drift flag
        """
        if not current or not reference:
            raise ValueError("Both current and reference data must be non-empty")

        try:
            from scipy.stats import ks_2samp

            # Perform two-sample KS test
            statistic, p_value = ks_2samp(current, reference)

            # Drift detected if p-value < significance level
            is_drifted = p_value < self.significance

            return DriftResult(
                ks_statistic=float(statistic),
                p_value=float(p_value),
                is_drifted=is_drifted,
                significance_level=self.significance,
            )

        except ImportError:
            # Fallback: simple mean/std comparison
            return self._simple_drift_detection(current, reference)

    def _simple_drift_detection(
        self, current: list[float], reference: list[float]
    ) -> DriftResult:
        """Simple drift detection using mean and standard deviation.

        Args:
            current: Current data
            reference: Reference data

        Returns:
            DriftResult with simplified drift detection
        """
        import statistics

        # Calculate means and standard deviations
        current_mean = statistics.mean(current)
        reference_mean = statistics.mean(reference)

        current_std = statistics.stdev(current) if len(current) > 1 else 0.0
        reference_std = statistics.stdev(reference) if len(reference) > 1 else 0.0

        # Calculate normalized difference
        pooled_std = ((current_std + reference_std) / 2) or 1.0
        normalized_diff = abs(current_mean - reference_mean) / pooled_std

        # Simple threshold: drift if difference > 2 standard deviations
        is_drifted = normalized_diff > 2.0

        # Create pseudo p-value (0.05 threshold corresponds to ~2 std)
        pseudo_p_value = max(0.0, min(1.0, 0.05 / (normalized_diff or 0.1)))

        return DriftResult(
            ks_statistic=normalized_diff,
            p_value=pseudo_p_value,
            is_drifted=is_drifted,
            significance_level=self.significance,
        )
