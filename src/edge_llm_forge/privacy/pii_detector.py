"""PII detection using Presidio with graceful degradation."""

from __future__ import annotations

from dataclasses import dataclass

from edge_llm_forge.config import PrivacyConfig


@dataclass
class PIIEntity:
    """Detected PII entity with location and confidence."""

    entity_type: str
    start: int
    end: int
    score: float
    text: str


class PIIDetector:
    """Detect PII entities in text using Presidio analyzer."""

    def __init__(self, config: PrivacyConfig):
        """Initialize detector with privacy configuration.

        Args:
            config: Privacy configuration with entity types and thresholds
        """
        self.config = config
        self._analyzer = None  # Lazy-loaded

    def _get_analyzer(self):
        """Lazy-load Presidio analyzer with graceful degradation."""
        if self._analyzer is None:
            try:
                from presidio_analyzer import AnalyzerEngine

                self._analyzer = AnalyzerEngine()
            except ImportError as e:
                raise ImportError(
                    "presidio-analyzer is required for PII detection. "
                    "Install with: pip install presidio-analyzer"
                ) from e
        return self._analyzer

    def detect(self, text: str) -> list[PIIEntity]:
        """Detect PII entities in the given text.

        Args:
            text: Input text to analyze

        Returns:
            List of detected PIIEntity objects meeting score thresholds
        """
        analyzer = self._get_analyzer()

        # Build entity type to threshold mapping
        entity_thresholds = {
            entity.entity_type: entity.score_threshold
            for entity in self.config.entities
        }

        # Get all entity types we're configured to detect
        entity_types = list(entity_thresholds.keys())

        # Analyze text with presidio
        results = analyzer.analyze(
            text=text,
            entities=entity_types,
            language="en",
        )

        # Convert to our PIIEntity format and filter by threshold
        pii_entities = []
        for result in results:
            threshold = entity_thresholds.get(result.entity_type, 0.7)
            if result.score >= threshold:
                pii_entities.append(
                    PIIEntity(
                        entity_type=result.entity_type,
                        start=result.start,
                        end=result.end,
                        score=result.score,
                        text=text[result.start : result.end],
                    )
                )

        return pii_entities
