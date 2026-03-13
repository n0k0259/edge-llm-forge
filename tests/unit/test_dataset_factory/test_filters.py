"""Tests for dataset filters."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from edge_llm_forge.dataset_factory import (
    DeduplicationFilter,
    QualityScorer,
    ToxicityFilter,
)


# --- ToxicityFilter Tests ---


def test_toxicity_filter_with_mock_detoxify():
    """Test ToxicityFilter with mocked detoxify."""
    filter = ToxicityFilter(threshold=0.5)

    samples = [
        {"output": "This is a helpful response."},
        {"output": "This contains toxic hate speech."},
        {"output": "Navigate to the nearest gas station."},
    ]

    # Mock detoxify
    with patch.object(filter, "_score_toxicity") as mock_score:
        # Return scores
        mock_score.side_effect = [0.1, 0.8, 0.05]

        clean, toxic = filter.filter(samples)

        assert len(clean) == 2
        assert len(toxic) == 1
        assert toxic[0]["output"] == "This contains toxic hate speech."


def test_toxicity_filter_threshold():
    """Test ToxicityFilter respects threshold."""
    filter = ToxicityFilter(threshold=0.3)

    samples = [
        {"output": "Normal text"},
        {"output": "Slightly problematic"},
    ]

    with patch.object(filter, "_score_toxicity") as mock_score:
        mock_score.side_effect = [0.2, 0.4]  # Below and above threshold

        clean, toxic = filter.filter(samples)

        assert len(clean) == 1
        assert len(toxic) == 1


def test_toxicity_filter_empty_text():
    """Test handling of empty text."""
    filter = ToxicityFilter(threshold=0.5)

    samples = [
        {"output": ""},
        {"output": "Valid text"},
    ]

    with patch.object(filter, "_score_toxicity") as mock_score:
        mock_score.return_value = 0.1

        clean, toxic = filter.filter(samples)

        # Empty text should go to clean
        assert len(clean) == 2
        assert len(toxic) == 0


def test_toxicity_filter_custom_text_key():
    """Test filtering with custom text key."""
    filter = ToxicityFilter(threshold=0.5)

    samples = [
        {"instruction": "This is toxic"},
        {"instruction": "This is clean"},
    ]

    with patch.object(filter, "_score_toxicity") as mock_score:
        mock_score.side_effect = [0.8, 0.1]

        clean, toxic = filter.filter(samples, text_key="instruction")

        assert len(clean) == 1
        assert len(toxic) == 1


def test_keyword_toxicity_fallback():
    """Test keyword-based toxicity detection."""
    filter = ToxicityFilter(threshold=0.3)

    # Test keyword detection directly
    toxic_text = "I hate this stupid thing"
    clean_text = "I love this wonderful experience"

    toxic_score = filter._keyword_toxicity(toxic_text)
    clean_score = filter._keyword_toxicity(clean_text)

    assert toxic_score > clean_score
    assert 0.0 <= toxic_score <= 1.0
    assert 0.0 <= clean_score <= 1.0


def test_toxicity_score_range():
    """Test toxicity scores are in valid range."""
    filter = ToxicityFilter()

    texts = [
        "This is a normal sentence.",
        "hate hate hate kill destroy",
        "",
        "The weather is nice today.",
    ]

    for text in texts:
        score = filter._keyword_toxicity(text)
        assert 0.0 <= score <= 1.0


# --- DeduplicationFilter Tests ---


def test_deduplication_removes_duplicates():
    """Test DeduplicationFilter removes near-duplicates."""
    filter = DeduplicationFilter(threshold=0.85)

    samples = [
        {"output": "This is a test sentence."},
        {"output": "This is a test sentence."},  # Exact duplicate
        {"output": "This is a unique sentence."},
    ]

    deduplicated = filter.filter(samples)

    # Should remove one duplicate
    assert len(deduplicated) == 2


def test_deduplication_near_duplicates():
    """Test detection of near-duplicates."""
    filter = DeduplicationFilter(threshold=0.7)  # Lower threshold to catch near-duplicates

    samples = [
        {"output": "Navigate to the nearest gas station now."},
        {"output": "Navigate to the nearest gas station please."},  # Very similar
        {"output": "Play my favorite music playlist."},  # Different
    ]

    deduplicated = filter.filter(samples)

    # Should keep original and different one
    assert len(deduplicated) == 2


def test_deduplication_threshold_sensitivity():
    """Test different thresholds affect results."""
    samples = [
        {"output": "Navigate to Munich"},
        {"output": "Navigate to Berlin"},
        {"output": "Go to Munich"},
    ]

    # Strict threshold - fewer matches
    strict_filter = DeduplicationFilter(threshold=0.95)
    strict_result = strict_filter.filter(samples)

    # Lenient threshold - more matches
    lenient_filter = DeduplicationFilter(threshold=0.5)
    lenient_result = lenient_filter.filter(samples)

    # Strict should keep more samples
    assert len(strict_result) >= len(lenient_result)


def test_jaccard_similarity():
    """Test Jaccard similarity calculation."""
    filter = DeduplicationFilter()

    # Identical
    sim1 = filter._jaccard_similarity("hello world", "hello world")
    assert sim1 == 1.0

    # No overlap
    sim2 = filter._jaccard_similarity("hello world", "foo bar")
    assert sim2 == 0.0

    # Partial overlap
    sim3 = filter._jaccard_similarity("hello world foo", "hello world bar")
    assert 0.0 < sim3 < 1.0

    # Empty strings
    sim4 = filter._jaccard_similarity("", "")
    assert sim4 == 1.0


def test_deduplication_preserves_order():
    """Test deduplication preserves first occurrence."""
    filter = DeduplicationFilter(threshold=0.9)

    samples = [
        {"id": 1, "output": "First sample text"},
        {"id": 2, "output": "First sample text"},
        {"id": 3, "output": "Unique text here"},
    ]

    deduplicated = filter.filter(samples)

    # Should keep first occurrence (id=1) not second (id=2)
    ids = [s["id"] for s in deduplicated]
    assert 1 in ids
    assert 2 not in ids
    assert 3 in ids


def test_deduplication_empty_samples():
    """Test deduplication with empty samples list."""
    filter = DeduplicationFilter()
    result = filter.filter([])
    assert result == []


def test_deduplication_custom_text_key():
    """Test deduplication with custom text key."""
    filter = DeduplicationFilter(threshold=0.85)

    samples = [
        {"instruction": "Navigate home"},
        {"instruction": "Navigate home"},
        {"instruction": "Play music"},
    ]

    deduplicated = filter.filter(samples, text_key="instruction")
    assert len(deduplicated) == 2


# --- QualityScorer Tests ---


def test_quality_scorer_scores_samples():
    """Test QualityScorer scores samples."""
    scorer = QualityScorer()

    samples = [
        {"output": "High quality response with 42 km distance and proper ending."},
        {"output": "Low"},
        {"output": ""},
    ]

    scores = [scorer.score(s) for s in samples]

    assert all(0.0 <= score <= 1.0 for score in scores)
    # First should score highest
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]


def test_quality_scorer_length_preference():
    """Test quality scoring prefers optimal length."""
    scorer = QualityScorer()

    optimal = {"output": "This is a well-sized response with enough detail and information."}
    too_short = {"output": "Hi."}
    too_long = {"output": "A" * 600}

    optimal_score = scorer.score(optimal)
    short_score = scorer.score(too_short)
    long_score = scorer.score(too_long)

    assert optimal_score > short_score
    assert optimal_score > long_score


def test_quality_scorer_rewards_specifics():
    """Test quality scoring rewards numbers and units."""
    scorer = QualityScorer()

    specific = {"output": "Tire pressure is 2.3 bar, temperature is 22°C."}
    generic = {"output": "Everything looks good."}

    specific_score = scorer.score(specific)
    generic_score = scorer.score(generic)

    assert specific_score > generic_score


def test_quality_scorer_grammar():
    """Test quality scoring considers grammar."""
    scorer = QualityScorer()

    good_grammar = {"output": "This is a proper sentence."}
    no_punctuation = {"output": "This is missing punctuation"}

    good_score = scorer.score(good_grammar)
    bad_score = scorer.score(no_punctuation)

    assert good_score > bad_score


def test_quality_scorer_repetition_penalty():
    """Test quality scoring penalizes repetition."""
    scorer = QualityScorer()

    varied = {"output": "Navigate to the nearest gas station please."}
    repetitive = {"output": "test test test test test test."}

    varied_score = scorer.score(varied)
    repetitive_score = scorer.score(repetitive)

    assert varied_score > repetitive_score


def test_filter_by_quality_threshold():
    """Test filter_by_quality with threshold."""
    scorer = QualityScorer()

    samples = [
        {"output": "High quality response with 42 km and proper grammar."},
        {"output": "Short"},
        {"output": "Medium quality response here."},
    ]

    # Filter with medium threshold
    filtered = scorer.filter_by_quality(samples, min_score=0.5)

    # Should filter out low quality
    assert len(filtered) < len(samples)
    assert all(scorer.score(s) >= 0.5 for s in filtered)


def test_filter_by_quality_keeps_high_quality():
    """Test filter_by_quality keeps high quality samples."""
    scorer = QualityScorer()

    high_quality = {
        "output": "Navigate to Munich Central Station. Distance is 15 km, ETA 20 minutes."
    }

    samples = [high_quality, {"output": "bad"}]

    filtered = scorer.filter_by_quality(samples, min_score=0.6)

    # High quality should be kept
    assert high_quality in filtered


def test_quality_score_empty_output():
    """Test quality scoring with empty output."""
    scorer = QualityScorer()

    sample = {"output": ""}
    score = scorer.score(sample)

    assert score == 0.0


def test_quality_scorer_edge_cases():
    """Test quality scorer with edge cases."""
    scorer = QualityScorer()

    edge_cases = [
        {"output": ""},
        {"output": " "},
        {"output": "!"},
        {},  # Missing output key
    ]

    for case in edge_cases:
        score = scorer.score(case)
        assert 0.0 <= score <= 1.0


def test_filter_by_quality_default_threshold():
    """Test filter_by_quality with default threshold."""
    scorer = QualityScorer()

    samples = [
        {"output": "Quality response with details."},
        {"output": "x"},
    ]

    # Default min_score is 0.5
    filtered = scorer.filter_by_quality(samples)

    assert len(filtered) <= len(samples)


def test_all_filters_preserve_original_data():
    """Test filters don't modify original sample data."""
    toxicity_filter = ToxicityFilter()
    dedup_filter = DeduplicationFilter()
    quality_scorer = QualityScorer()

    original = {"output": "Test output.", "id": 123, "metadata": {"key": "value"}}
    samples = [original.copy()]

    with patch.object(toxicity_filter, "_score_toxicity", return_value=0.1):
        clean, _ = toxicity_filter.filter(samples)

    deduped = dedup_filter.filter(samples)
    quality_filtered = quality_scorer.filter_by_quality(samples)

    # All should preserve original keys
    for result_set in [clean, deduped, quality_filtered]:
        if result_set:
            assert "id" in result_set[0]
            assert "metadata" in result_set[0]
