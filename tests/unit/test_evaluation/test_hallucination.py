"""Unit tests for hallucination detection."""

from __future__ import annotations

from unittest.mock import Mock, patch

import pytest

from edge_llm_forge.evaluation.hallucination import HallucinationDetector, HallucinationResult


def test_hallucination_result_dataclass():
    result = HallucinationResult(mean_score=0.3, scores_per_sample=[0.2, 0.4], flagged_indices=[1], threshold=0.5)
    assert result.mean_score == 0.3


def test_hallucination_detector_init():
    detector = HallucinationDetector(threshold=0.6)
    assert detector.threshold == 0.6
    assert detector.model is None


def test_hallucination_detector_defaults():
    detector = HallucinationDetector()
    assert detector.threshold == 0.5
    assert detector.nli_model_name == "cross-encoder/nli-deberta-v3-small"


def test_score_word_overlap_fallback():
    """Test scoring with word overlap fallback (no NLI model loaded)."""
    detector = HallucinationDetector(threshold=0.5)
    # Prevent NLI model from loading
    detector._load_nli_model = lambda: False

    result = detector.score(
        ["The car is red and fast", "The sky is green"],
        ["The car is red", "The sky is blue"],
    )
    assert isinstance(result, HallucinationResult)
    assert len(result.scores_per_sample) == 2
    assert 0 <= result.mean_score <= 1


def test_score_high_overlap():
    detector = HallucinationDetector(threshold=0.5)
    detector._load_nli_model = lambda: False
    result = detector.score(["The cat sat on the mat"], ["The cat sat on the mat"])
    assert result.mean_score < 0.5


def test_score_low_overlap():
    detector = HallucinationDetector(threshold=0.5)
    detector._load_nli_model = lambda: False
    result = detector.score(["Zebras dance in the moonlight"], ["The cat sat quietly"])
    assert result.mean_score > 0.5


def test_score_flagging():
    detector = HallucinationDetector(threshold=0.5)
    detector._load_nli_model = lambda: False
    result = detector.score(
        ["Similar text here", "Completely different content", "Another similar text"],
        ["Similar text here", "Expected content here", "Another similar text"],
    )
    assert 1 in result.flagged_indices


def test_score_mismatched_lengths():
    detector = HallucinationDetector()
    with pytest.raises(ValueError, match="must have same length"):
        detector.score(["pred1", "pred2"], ["ref1"])


def test_score_empty_lists():
    detector = HallucinationDetector()
    result = detector.score([], [])
    assert result.mean_score == 0.0
    assert result.scores_per_sample == []


def test_word_overlap_score_empty_reference():
    assert HallucinationDetector()._word_overlap_score("some prediction", "") == 0.5


def test_word_overlap_score_identical():
    assert HallucinationDetector()._word_overlap_score("the quick brown fox", "the quick brown fox") == 0.0


def test_word_overlap_score_no_overlap():
    assert HallucinationDetector()._word_overlap_score("aaa bbb ccc", "xxx yyy zzz") == 1.0


def test_word_overlap_case_insensitive():
    assert HallucinationDetector()._word_overlap_score("The Cat", "the cat") == 0.0
    assert HallucinationDetector()._word_overlap_score("THE CAT", "the cat") == 0.0
