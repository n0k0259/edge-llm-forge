"""Pseudonymization strategies: hash, replace, redact."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

from edge_llm_forge.config import PrivacyConfig, PrivacyStrategy
from edge_llm_forge.privacy.pii_detector import PIIEntity


@dataclass
class PseudonymizedResult:
    """Result of pseudonymization with tracking."""

    original_text: str
    pseudonymized_text: str
    operations: list[dict[str, str | int]]


class Pseudonymizer:
    """Apply pseudonymization strategies to detected PII entities."""

    def __init__(self, config: PrivacyConfig):
        """Initialize pseudonymizer with privacy configuration.

        Args:
            config: Privacy configuration with strategies and secrets
        """
        self.config = config
        self._faker = None  # Lazy-loaded

    def _get_faker(self):
        """Lazy-load Faker with configured locale."""
        if self._faker is None:
            try:
                from faker import Faker

                self._faker = Faker(self.config.locale)
            except ImportError as e:
                raise ImportError(
                    "faker is required for REPLACE strategy. "
                    "Install with: pip install faker"
                ) from e
        return self._faker

    def _hash_text(self, text: str) -> str:
        """Apply HMAC-SHA256 hash to text.

        Args:
            text: Text to hash

        Returns:
            First 16 characters of hex digest
        """
        secret = self.config.hmac_secret.encode()
        return hmac.new(secret, text.encode(), hashlib.sha256).hexdigest()[:16]

    def _replace_text(self, entity_type: str, text: str) -> str:
        """Generate realistic replacement using Faker.

        Args:
            entity_type: Type of entity to replace
            text: Original text (used for seeding to maintain consistency)

        Returns:
            Fake replacement text appropriate for entity type
        """
        faker = self._get_faker()

        # Seed with hash of original text for consistency
        seed_value = int(hashlib.md5(text.encode()).hexdigest(), 16) % (10**8)
        faker.seed_instance(seed_value)

        # Map entity types to Faker methods
        entity_map = {
            "PERSON": faker.name,
            "EMAIL_ADDRESS": faker.email,
            "PHONE_NUMBER": faker.phone_number,
            "LOCATION": faker.city,
            "CREDIT_CARD": faker.credit_card_number,
            "DATE_TIME": lambda: faker.date_time().strftime("%Y-%m-%d %H:%M:%S"),
            "US_SSN": faker.ssn,
            "IP_ADDRESS": faker.ipv4,
            "URL": faker.url,
        }

        generator = entity_map.get(entity_type, faker.word)
        return generator()

    def _redact_text(self, entity_type: str) -> str:
        """Generate redaction placeholder.

        Args:
            entity_type: Type of entity being redacted

        Returns:
            Redaction placeholder like [REDACTED_PERSON]
        """
        return f"[REDACTED_{entity_type}]"

    def _get_strategy(self, entity_type: str) -> PrivacyStrategy:
        """Get pseudonymization strategy for entity type.

        Args:
            entity_type: Type of entity

        Returns:
            Strategy to use (default: REPLACE)
        """
        for entity in self.config.entities:
            if entity.entity_type == entity_type:
                return entity.strategy
        return PrivacyStrategy.REPLACE

    def pseudonymize(
        self, text: str, detections: list[PIIEntity]
    ) -> PseudonymizedResult:
        """Apply pseudonymization to detected PII entities.

        Args:
            text: Original text
            detections: List of detected PII entities

        Returns:
            PseudonymizedResult with transformed text and operation log
        """
        # Sort detections by position (reverse order to maintain offsets)
        sorted_detections = sorted(detections, key=lambda x: x.start, reverse=True)

        pseudonymized = text
        operations = []

        for detection in sorted_detections:
            strategy = self._get_strategy(detection.entity_type)
            original_text = detection.text

            # Apply strategy
            if strategy == PrivacyStrategy.HASH:
                replacement = self._hash_text(original_text)
            elif strategy == PrivacyStrategy.REPLACE:
                replacement = self._replace_text(detection.entity_type, original_text)
            elif strategy == PrivacyStrategy.REDACT:
                replacement = self._redact_text(detection.entity_type)
            else:
                replacement = original_text  # Fallback

            # Replace in text (processing in reverse maintains offsets)
            pseudonymized = (
                pseudonymized[: detection.start]
                + replacement
                + pseudonymized[detection.end :]
            )

            # Log operation
            operations.append(
                {
                    "entity_type": detection.entity_type,
                    "strategy": strategy.value,
                    "start": detection.start,
                    "end": detection.end,
                    "original": original_text,
                    "replacement": replacement,
                }
            )

        # Reverse operations to match original order
        operations.reverse()

        return PseudonymizedResult(
            original_text=text,
            pseudonymized_text=pseudonymized,
            operations=operations,
        )
