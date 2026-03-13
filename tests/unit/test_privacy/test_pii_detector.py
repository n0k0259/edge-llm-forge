"""Tests for PII detection."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from edge_llm_forge.config import PIIEntityConfig, PrivacyConfig
from edge_llm_forge.privacy.pii_detector import PIIDetector, PIIEntity


@pytest.fixture
def privacy_config():
    return PrivacyConfig(
        entities=[
            PIIEntityConfig(entity_type="PERSON", score_threshold=0.8),
            PIIEntityConfig(entity_type="EMAIL_ADDRESS", score_threshold=0.7),
            PIIEntityConfig(entity_type="PHONE_NUMBER", score_threshold=0.75),
        ],
        hmac_secret="test-secret",
    )


@pytest.fixture
def mock_analyzer_result():
    mock_result = MagicMock()
    mock_result.entity_type = "PERSON"
    mock_result.start = 11
    mock_result.end = 21
    mock_result.score = 0.95
    return mock_result


def _patch_presidio():
    """Patch presidio_analyzer at the import level."""
    mock_engine_cls = MagicMock()
    mock_module = MagicMock()
    mock_module.AnalyzerEngine = mock_engine_cls
    return patch.dict("sys.modules", {"presidio_analyzer": mock_module}), mock_engine_cls


def test_pii_detector_init(privacy_config):
    detector = PIIDetector(privacy_config)
    assert detector.config == privacy_config
    assert detector._analyzer is None


def test_detect_returns_correct_entities(privacy_config, mock_analyzer_result):
    patcher, mock_engine_cls = _patch_presidio()
    with patcher:
        mock_instance = MagicMock()
        mock_instance.analyze.return_value = [mock_analyzer_result]
        mock_engine_cls.return_value = mock_instance

        detector = PIIDetector(privacy_config)
        detector._analyzer = None  # Force reload
        text = "My name is John Smith and I live in Munich."
        results = detector.detect(text)

        assert len(results) == 1
        assert isinstance(results[0], PIIEntity)
        assert results[0].entity_type == "PERSON"
        assert results[0].start == 11
        assert results[0].end == 21
        assert results[0].score == 0.95
        assert results[0].text == "John Smith"


def test_detect_filters_by_threshold(privacy_config):
    patcher, mock_engine_cls = _patch_presidio()
    with patcher:
        low_score = MagicMock()
        low_score.entity_type = "PERSON"
        low_score.start = 0
        low_score.end = 10
        low_score.score = 0.75  # Below threshold of 0.8

        high_score = MagicMock()
        high_score.entity_type = "EMAIL_ADDRESS"
        high_score.start = 20
        high_score.end = 35
        high_score.score = 0.85

        mock_instance = MagicMock()
        mock_instance.analyze.return_value = [low_score, high_score]
        mock_engine_cls.return_value = mock_instance

        detector = PIIDetector(privacy_config)
        text = "Person name and email@example.com here"
        results = detector.detect(text)

        assert len(results) == 1
        assert results[0].entity_type == "EMAIL_ADDRESS"


def test_detect_with_multiple_entity_types(privacy_config):
    patcher, mock_engine_cls = _patch_presidio()
    with patcher:
        person = MagicMock(entity_type="PERSON", start=11, end=21, score=0.90)
        email = MagicMock(entity_type="EMAIL_ADDRESS", start=35, end=52, score=0.92)
        phone = MagicMock(entity_type="PHONE_NUMBER", start=60, end=75, score=0.88)

        mock_instance = MagicMock()
        mock_instance.analyze.return_value = [person, email, phone]
        mock_engine_cls.return_value = mock_instance

        detector = PIIDetector(privacy_config)
        text = "My name is John Smith, email is john@example.com, phone +1234567890"
        results = detector.detect(text)

        assert len(results) == 3
        assert results[0].entity_type == "PERSON"
        assert results[1].entity_type == "EMAIL_ADDRESS"
        assert results[2].entity_type == "PHONE_NUMBER"


def test_detect_no_entities_found(privacy_config):
    patcher, mock_engine_cls = _patch_presidio()
    with patcher:
        mock_instance = MagicMock()
        mock_instance.analyze.return_value = []
        mock_engine_cls.return_value = mock_instance

        detector = PIIDetector(privacy_config)
        results = detector.detect("This text contains no PII.")
        assert len(results) == 0


def test_detector_without_presidio_raises_import_error(privacy_config):
    with patch.dict("sys.modules", {"presidio_analyzer": None}):
        detector = PIIDetector(privacy_config)
        with pytest.raises(ImportError, match="presidio-analyzer is required"):
            detector.detect("some text")


def test_detector_lazy_loads_analyzer(privacy_config):
    patcher, mock_engine_cls = _patch_presidio()
    with patcher:
        mock_instance = MagicMock()
        mock_instance.analyze.return_value = []
        mock_engine_cls.return_value = mock_instance

        detector = PIIDetector(privacy_config)
        assert detector._analyzer is None

        detector.detect("test")
        assert detector._analyzer is not None

        # Second call should reuse
        initial_call_count = mock_engine_cls.call_count
        detector.detect("test2")
        assert mock_engine_cls.call_count == initial_call_count
