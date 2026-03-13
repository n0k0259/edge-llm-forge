"""Unit tests for drift detection."""

from __future__ import annotations

import random
from unittest.mock import patch

import pytest

from edge_llm_forge.evaluation.drift import DriftDetector, DriftResult


def test_drift_result_dataclass():
    result = DriftResult(ks_statistic=0.15, p_value=0.03, is_drifted=True, significance_level=0.05)
    assert result.ks_statistic == 0.15
    assert result.p_value == 0.03
    assert result.is_drifted is True


def test_drift_detector_init():
    detector = DriftDetector(significance=0.01)
    assert detector.significance == 0.01


def test_drift_detector_defaults():
    assert DriftDetector().significance == 0.05


def test_detect_same_distribution():
    detector = DriftDetector(significance=0.05)
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = detector.detect(data, data)
    assert result.is_drifted == False  # noqa: E712
    assert result.p_value > 0.05


def test_detect_different_distributions():
    detector = DriftDetector(significance=0.05)
    current = [1.0, 2.0, 3.0, 4.0, 5.0]
    reference = [10.0, 20.0, 30.0, 40.0, 50.0]
    result = detector.detect(current, reference)
    assert result.is_drifted == True  # noqa: E712


def test_detect_empty_current():
    with pytest.raises(ValueError, match="must be non-empty"):
        DriftDetector().detect([], [1.0, 2.0])


def test_detect_empty_reference():
    with pytest.raises(ValueError, match="must be non-empty"):
        DriftDetector().detect([1.0, 2.0], [])


def test_simple_drift_detection_no_drift():
    detector = DriftDetector()
    result = detector._simple_drift_detection([1.0, 2.0, 3.0, 4.0, 5.0], [1.1, 2.1, 3.1, 4.1, 5.1])
    assert isinstance(result, DriftResult)
    assert result.is_drifted is False


def test_simple_drift_detection_with_drift():
    detector = DriftDetector()
    result = detector._simple_drift_detection([1.0, 2.0, 3.0], [10.0, 20.0, 30.0])
    assert result.is_drifted is True


def test_simple_drift_detection_single_values():
    result = DriftDetector()._simple_drift_detection([5.0], [5.0])
    assert result.is_drifted is False


def test_detect_significance_level():
    detector = DriftDetector(significance=0.01)
    current = [1.0, 2.0, 3.0, 4.0, 5.0] * 10
    reference = [1.1, 2.1, 3.1, 4.1, 5.1] * 10
    result = detector.detect(current, reference)
    assert result.significance_level == 0.01


def test_detect_larger_sample_size():
    random.seed(42)
    current = [random.gauss(5, 1) for _ in range(100)]
    reference = [random.gauss(5, 1) for _ in range(100)]
    result = DriftDetector().detect(current, reference)
    assert isinstance(result, DriftResult)


def test_detect_shifted_distribution():
    random.seed(42)
    current = [random.gauss(5, 1) for _ in range(50)]
    reference = [random.gauss(8, 1) for _ in range(50)]
    result = DriftDetector().detect(current, reference)
    assert result.is_drifted == True  # noqa: E712


def test_simple_drift_pseudo_p_value():
    result = DriftDetector(significance=0.05)._simple_drift_detection([5.0], [5.0])
    assert result.p_value >= 0.05
    assert result.is_drifted is False


def test_detect_fallback_to_simple():
    """Test fallback to simple detection when scipy unavailable."""
    with patch.dict("sys.modules", {"scipy": None, "scipy.stats": None}):
        detector = DriftDetector()
        result = detector.detect([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        assert isinstance(result, DriftResult)
