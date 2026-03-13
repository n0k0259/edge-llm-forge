"""Tests for DatasetMixer."""

from __future__ import annotations

import pytest

from edge_llm_forge.dataset_factory import DatasetMixer


@pytest.fixture
def sample_sources():
    """Sample data sources for testing."""
    return {
        "source_a": [{"id": i, "text": f"Sample A{i}"} for i in range(100)],
        "source_b": [{"id": i, "text": f"Sample B{i}"} for i in range(50)],
        "source_c": [{"id": i, "text": f"Sample C{i}"} for i in range(75)],
    }


def test_weighted_sampling_respects_proportions(sample_sources):
    """Test weighted sampling respects proportions."""
    mixer = DatasetMixer(seed=42)

    weights = {
        "source_a": 0.5,  # 50%
        "source_b": 0.3,  # 30%
        "source_c": 0.2,  # 20%
    }

    total = 100
    mixed = mixer.mix(sample_sources, weights, total)

    assert len(mixed) == total

    # Count samples from each source
    source_counts = {}
    for sample in mixed:
        source = sample["_source"]
        source_counts[source] = source_counts.get(source, 0) + 1

    # Check proportions (with tolerance)
    tolerance = 0.15  # 15% tolerance
    assert abs(source_counts["source_a"] / total - 0.5) < tolerance
    assert abs(source_counts["source_b"] / total - 0.3) < tolerance
    assert abs(source_counts["source_c"] / total - 0.2) < tolerance


def test_source_key_added(sample_sources):
    """Test _source key is added to each sample."""
    mixer = DatasetMixer(seed=42)

    weights = {"source_a": 0.6, "source_b": 0.4}
    mixed = mixer.mix(sample_sources, weights, 50)

    for sample in mixed:
        assert "_source" in sample
        assert sample["_source"] in ["source_a", "source_b"]


def test_deterministic_with_same_seed(sample_sources):
    """Test deterministic results with same seed."""
    mixer1 = DatasetMixer(seed=42)
    mixer2 = DatasetMixer(seed=42)

    weights = {"source_a": 0.5, "source_b": 0.5}

    mixed1 = mixer1.mix(sample_sources, weights, 50)
    mixed2 = mixer2.mix(sample_sources, weights, 50)

    assert len(mixed1) == len(mixed2)

    for s1, s2 in zip(mixed1, mixed2):
        assert s1["id"] == s2["id"]
        assert s1["text"] == s2["text"]
        assert s1["_source"] == s2["_source"]


def test_different_seeds_produce_different_order(sample_sources):
    """Test different seeds produce different sampling."""
    mixer1 = DatasetMixer(seed=42)
    mixer2 = DatasetMixer(seed=123)

    weights = {"source_a": 0.5, "source_b": 0.5}

    mixed1 = mixer1.mix(sample_sources, weights, 50)
    mixed2 = mixer2.mix(sample_sources, weights, 50)

    # Should have some differences in order or selection
    differences = sum(1 for s1, s2 in zip(mixed1, mixed2) if s1["id"] != s2["id"])
    assert differences > 0


def test_weights_not_summing_to_one(sample_sources):
    """Test weights are normalized if they don't sum to 1."""
    mixer = DatasetMixer(seed=42)

    # Weights sum to 2.0
    weights = {
        "source_a": 1.0,
        "source_b": 0.6,
        "source_c": 0.4,
    }

    total = 100
    mixed = mixer.mix(sample_sources, weights, total)

    # Should still produce correct total
    assert len(mixed) == total

    # Should still be proportional
    source_counts = {}
    for sample in mixed:
        source = sample["_source"]
        source_counts[source] = source_counts.get(source, 0) + 1

    # Check relative proportions (source_a should be 50%, b 30%, c 20%)
    tolerance = 0.15
    assert abs(source_counts["source_a"] / total - 0.5) < tolerance


def test_requesting_more_than_available(sample_sources):
    """Test requesting more samples than available in source."""
    mixer = DatasetMixer(seed=42)

    # source_b has only 50 samples
    weights = {"source_b": 1.0}
    mixed = mixer.mix(sample_sources, weights, 100)

    # Should get as many as available
    assert len(mixed) <= 50


def test_original_samples_not_modified(sample_sources):
    """Test original samples are not modified."""
    mixer = DatasetMixer(seed=42)

    # Store original
    original_a_0 = sample_sources["source_a"][0].copy()

    weights = {"source_a": 1.0}
    mixer.mix(sample_sources, weights, 10)

    # Original should be unchanged
    assert sample_sources["source_a"][0] == original_a_0
    assert "_source" not in sample_sources["source_a"][0]


def test_curriculum_mix_stages():
    """Test curriculum_mix creates correct number of samples."""
    mixer = DatasetMixer(seed=42)

    sources = {
        "easy": [{"id": i, "difficulty": "easy"} for i in range(100)],
        "hard": [{"id": i, "difficulty": "hard"} for i in range(100)],
    }

    schedule = [
        {"easy": 0.9, "hard": 0.1},  # Stage 0: mostly easy
        {"easy": 0.5, "hard": 0.5},  # Stage 1: balanced
        {"easy": 0.1, "hard": 0.9},  # Stage 2: mostly hard
    ]

    steps_per_stage = 20
    curriculum_data = mixer.curriculum_mix(sources, schedule, steps_per_stage)

    # Should have steps_per_stage * len(schedule) samples
    assert len(curriculum_data) == steps_per_stage * len(schedule)


def test_curriculum_mix_stage_metadata():
    """Test curriculum_mix adds stage metadata."""
    mixer = DatasetMixer(seed=42)

    sources = {
        "source_a": [{"id": i} for i in range(50)],
        "source_b": [{"id": i} for i in range(50)],
    }

    schedule = [
        {"source_a": 1.0},
        {"source_b": 1.0},
    ]

    steps_per_stage = 10
    curriculum_data = mixer.curriculum_mix(sources, schedule, steps_per_stage)

    # Check stage metadata
    for i, sample in enumerate(curriculum_data):
        assert "_curriculum_stage" in sample
        expected_stage = i // steps_per_stage
        assert sample["_curriculum_stage"] == expected_stage


def test_curriculum_mix_preserves_source_tag():
    """Test curriculum_mix preserves _source tag."""
    mixer = DatasetMixer(seed=42)

    sources = {
        "source_a": [{"id": i} for i in range(50)],
    }

    schedule = [{"source_a": 1.0}]
    curriculum_data = mixer.curriculum_mix(sources, schedule, steps_per_stage=10)

    for sample in curriculum_data:
        assert "_source" in sample
        assert sample["_source"] == "source_a"


def test_empty_sources():
    """Test with empty sources dict."""
    mixer = DatasetMixer(seed=42)
    mixed = mixer.mix({}, {}, 10)
    assert mixed == []


def test_missing_source_in_weights(sample_sources):
    """Test when weight references non-existent source."""
    mixer = DatasetMixer(seed=42)

    weights = {
        "source_a": 0.5,
        "nonexistent": 0.5,
    }

    mixed = mixer.mix(sample_sources, weights, 50)

    # Should only sample from existing sources
    for sample in mixed:
        assert sample["_source"] in sample_sources


def test_single_source(sample_sources):
    """Test mixing with single source."""
    mixer = DatasetMixer(seed=42)

    weights = {"source_a": 1.0}
    mixed = mixer.mix(sample_sources, weights, 30)

    assert len(mixed) == 30
    assert all(sample["_source"] == "source_a" for sample in mixed)


def test_default_seed():
    """Test default seed is 42."""
    mixer = DatasetMixer()
    assert mixer.seed == 42
