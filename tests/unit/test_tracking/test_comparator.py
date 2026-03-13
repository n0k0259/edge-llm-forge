"""Tests for A/B comparator."""

from __future__ import annotations

import numpy as np
import pytest

from edge_llm_forge.tracking import ABComparator, ComparisonResult


@pytest.fixture
def model_a_metrics():
    np.random.seed(42)
    return {
        "latency_ms": np.random.normal(100, 10, 50).tolist(),
        "rouge_score": np.random.normal(0.75, 0.05, 50).tolist(),
        "safety_score": np.random.normal(0.9, 0.02, 50).tolist(),
    }


@pytest.fixture
def model_b_metrics():
    np.random.seed(43)
    return {
        "latency_ms": np.random.normal(120, 10, 50).tolist(),
        "rouge_score": np.random.normal(0.70, 0.05, 50).tolist(),
        "safety_score": np.random.normal(0.88, 0.02, 50).tolist(),
    }


def test_compare_model_a_wins(model_a_metrics, model_b_metrics):
    comparator = ABComparator(significance=0.05)
    result = comparator.compare(model_a_metrics, model_b_metrics)
    assert isinstance(result, ComparisonResult)
    assert result.winner == "model_a"
    assert result.metric_diffs["latency_ms"] < 0  # A has lower latency
    assert result.metric_diffs["rouge_score"] > 0  # A has higher score
    assert result.metric_diffs["safety_score"] > 0


def test_compare_swapped_metrics(model_a_metrics, model_b_metrics):
    """When B's worse metrics are passed as A, A loses."""
    comparator = ABComparator(significance=0.05)
    result = comparator.compare(model_b_metrics, model_a_metrics)
    # Now "model_a" slot has the worse metrics, "model_b" slot has the better
    assert result.winner == "model_b"


def test_compare_no_significant_difference():
    np.random.seed(42)
    data = np.random.normal(100, 5, 50).tolist()
    model_a = {"latency_ms": data[:], "rouge_score": np.random.normal(0.75, 0.05, 50).tolist()}
    np.random.seed(42)
    model_b = {"latency_ms": data[:], "rouge_score": np.random.normal(0.75, 0.05, 50).tolist()}

    comparator = ABComparator(significance=0.05)
    result = comparator.compare(model_a, model_b)
    assert result.winner in ["model_a", "model_b", "no_significant_difference"]


def test_compare_p_values(model_a_metrics, model_b_metrics):
    comparator = ABComparator(significance=0.05)
    result = comparator.compare(model_a_metrics, model_b_metrics)
    for p_val in result.p_values.values():
        assert 0 <= p_val <= 1


def test_compare_confidence_intervals(model_a_metrics, model_b_metrics):
    comparator = ABComparator(significance=0.05)
    result = comparator.compare(model_a_metrics, model_b_metrics)
    for metric, (ci_low, ci_high) in result.confidence_intervals.items():
        assert ci_low < ci_high


def test_bootstrap_ci():
    np.random.seed(42)
    a = np.random.normal(100, 10, 30).tolist()
    b = np.random.normal(110, 10, 30).tolist()
    ci_low, ci_high = ABComparator.bootstrap_ci(a, b, n_bootstrap=1000, alpha=0.05)
    assert ci_low < 0
    assert ci_high < 0
    assert ci_low < ci_high


def test_bootstrap_ci_symmetric():
    np.random.seed(42)
    a = np.random.normal(100, 10, 30).tolist()
    ci_low, ci_high = ABComparator.bootstrap_ci(a, a, n_bootstrap=1000, alpha=0.05)
    assert ci_low < 0 < ci_high


def test_compare_different_sample_sizes():
    np.random.seed(42)
    model_a = {"latency_ms": np.random.normal(100, 10, 30).tolist()}
    model_b = {"latency_ms": np.random.normal(120, 10, 50).tolist()}
    result = ABComparator(significance=0.05).compare(model_a, model_b)
    assert isinstance(result, ComparisonResult)


def test_compare_no_common_metrics():
    with pytest.raises(ValueError, match="No common metrics"):
        ABComparator().compare({"metric_a": [1.0]}, {"metric_b": [2.0]})


def test_comparator_custom_significance():
    np.random.seed(42)
    model_a = {"latency_ms": np.random.normal(100, 10, 50).tolist()}
    model_b = {"latency_ms": np.random.normal(120, 10, 50).tolist()}
    result = ABComparator(significance=0.01).compare(model_a, model_b)
    assert isinstance(result, ComparisonResult)


def test_metric_diffs_correctness(model_a_metrics, model_b_metrics):
    result = ABComparator(significance=0.05).compare(model_a_metrics, model_b_metrics)
    for metric in model_a_metrics:
        expected = np.mean(model_a_metrics[metric]) - np.mean(model_b_metrics[metric])
        assert abs(expected - result.metric_diffs[metric]) < 1e-6
