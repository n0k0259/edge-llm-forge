"""Tests for pseudonymization strategies."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from edge_llm_forge.config import PIIEntityConfig, PrivacyConfig, PrivacyStrategy
from edge_llm_forge.privacy.pii_detector import PIIEntity
from edge_llm_forge.privacy.pseudonymizer import Pseudonymizer, PseudonymizedResult


@pytest.fixture
def privacy_config():
    return PrivacyConfig(
        entities=[
            PIIEntityConfig(entity_type="PERSON", strategy=PrivacyStrategy.REPLACE),
            PIIEntityConfig(entity_type="EMAIL_ADDRESS", strategy=PrivacyStrategy.HASH),
            PIIEntityConfig(entity_type="LOCATION", strategy=PrivacyStrategy.REDACT),
        ],
        hmac_secret="test-secret-key",
        locale="en_US",
    )


def _patch_faker():
    """Patch faker at import level."""
    mock_faker_instance = MagicMock()
    mock_faker_cls = MagicMock(return_value=mock_faker_instance)
    mock_module = MagicMock()
    mock_module.Faker = mock_faker_cls
    return patch.dict("sys.modules", {"faker": mock_module}), mock_faker_instance


def test_pseudonymizer_init(privacy_config):
    p = Pseudonymizer(privacy_config)
    assert p.config == privacy_config
    assert p._faker is None


def test_hash_strategy_produces_consistent_hashes(privacy_config):
    p = Pseudonymizer(privacy_config)
    hash1 = p._hash_text("sensitive@example.com")
    hash2 = p._hash_text("sensitive@example.com")
    assert hash1 == hash2
    assert len(hash1) == 16
    assert hash1 != "sensitive@example.com"


def test_hash_strategy_different_for_different_input(privacy_config):
    p = Pseudonymizer(privacy_config)
    assert p._hash_text("text1@example.com") != p._hash_text("text2@example.com")


def test_replace_strategy_produces_different_text(privacy_config):
    patcher, mock_faker = _patch_faker()
    with patcher:
        mock_faker.name.return_value = "Jane Doe"
        mock_faker.email.return_value = "fake@example.com"

        p = Pseudonymizer(privacy_config)
        p._faker = None  # Reset to force reload
        replacement = p._replace_text("PERSON", "John Smith")
        assert replacement == "Jane Doe"


def test_redact_strategy_produces_placeholder(privacy_config):
    p = Pseudonymizer(privacy_config)
    assert p._redact_text("PERSON") == "[REDACTED_PERSON]"
    assert p._redact_text("EMAIL_ADDRESS") == "[REDACTED_EMAIL_ADDRESS]"
    assert p._redact_text("LOCATION") == "[REDACTED_LOCATION]"


def test_pseudonymize_multiple_entities(privacy_config):
    patcher, mock_faker = _patch_faker()
    with patcher:
        mock_faker.name.return_value = "Jane Doe"

        p = Pseudonymizer(privacy_config)
        p._faker = None

        text = "My name is John Smith and email is john@example.com"
        detections = [
            PIIEntity(entity_type="PERSON", start=11, end=21, score=0.95, text="John Smith"),
            PIIEntity(entity_type="EMAIL_ADDRESS", start=36, end=52, score=0.92, text="john@example.com"),
        ]

        result = p.pseudonymize(text, detections)
        assert isinstance(result, PseudonymizedResult)
        assert result.original_text == text
        assert result.pseudonymized_text != text
        assert len(result.operations) == 2
        assert result.operations[0]["entity_type"] == "PERSON"
        assert result.operations[1]["entity_type"] == "EMAIL_ADDRESS"


def test_pseudonymize_preserves_text_structure(privacy_config):
    patcher, mock_faker = _patch_faker()
    with patcher:
        mock_faker.name.return_value = "FAKE"

        p = Pseudonymizer(privacy_config)
        p._faker = None

        text = "Hello John Smith, how are you?"
        detections = [
            PIIEntity(entity_type="PERSON", start=6, end=16, score=0.95, text="John Smith"),
        ]
        result = p.pseudonymize(text, detections)

        assert result.pseudonymized_text.startswith("Hello ")
        assert result.pseudonymized_text.endswith(", how are you?")
        assert "John Smith" not in result.pseudonymized_text


def test_pseudonymize_empty_detections(privacy_config):
    p = Pseudonymizer(privacy_config)
    text = "This text has no PII."
    result = p.pseudonymize(text, [])
    assert result.pseudonymized_text == text
    assert len(result.operations) == 0


def test_pseudonymize_overlapping_entities_processes_reverse_order(privacy_config):
    """Test that entities are processed in reverse order to maintain offsets."""
    p = Pseudonymizer(privacy_config)
    text = "John lives in Munich"
    detections = [
        PIIEntity(entity_type="PERSON", start=0, end=4, score=0.95, text="John"),
        PIIEntity(entity_type="LOCATION", start=14, end=20, score=0.90, text="Munich"),
    ]
    result = p.pseudonymize(text, detections)
    # PERSON -> REPLACE (needs faker), LOCATION -> REDACT
    assert "Munich" not in result.pseudonymized_text
    assert "[REDACTED_LOCATION]" in result.pseudonymized_text
    assert len(result.operations) == 2


def test_get_strategy_returns_configured_strategy(privacy_config):
    p = Pseudonymizer(privacy_config)
    assert p._get_strategy("PERSON") == PrivacyStrategy.REPLACE
    assert p._get_strategy("EMAIL_ADDRESS") == PrivacyStrategy.HASH
    assert p._get_strategy("LOCATION") == PrivacyStrategy.REDACT


def test_get_strategy_returns_default_for_unknown_entity(privacy_config):
    p = Pseudonymizer(privacy_config)
    assert p._get_strategy("UNKNOWN_TYPE") == PrivacyStrategy.REPLACE


def test_pseudonymizer_without_faker_raises_import_error(privacy_config):
    with patch.dict("sys.modules", {"faker": None}):
        p = Pseudonymizer(privacy_config)
        with pytest.raises(ImportError, match="faker is required for REPLACE strategy"):
            p._replace_text("PERSON", "John")


def test_replace_uses_seeded_faker_for_consistency(privacy_config):
    patcher, mock_faker = _patch_faker()
    with patcher:
        mock_faker.name.return_value = "Consistent Name"

        p = Pseudonymizer(privacy_config)
        p._faker = None

        r1 = p._replace_text("PERSON", "John Smith")
        r2 = p._replace_text("PERSON", "John Smith")

        assert mock_faker.seed_instance.call_count == 2
        seeds = [call[0][0] for call in mock_faker.seed_instance.call_args_list]
        assert seeds[0] == seeds[1]
        assert r1 == r2
