"""Data quality filters for dataset construction."""

from __future__ import annotations

from typing import Optional


class ToxicityFilter:
    """Filters toxic content from datasets."""

    def __init__(self, threshold: float = 0.3):
        """Initialize filter with toxicity threshold.

        Args:
            threshold: Toxicity score threshold (0-1)
        """
        self.threshold = threshold
        self._detoxify_model = None

    def filter(
        self,
        samples: list[dict],
        text_key: str = "output",
    ) -> tuple[list[dict], list[dict]]:
        """Filter samples by toxicity.

        Args:
            samples: List of samples to filter
            text_key: Key containing text to check

        Returns:
            Tuple of (clean_samples, toxic_samples)
        """
        clean = []
        toxic = []

        for sample in samples:
            text = sample.get(text_key, "")
            if not text:
                clean.append(sample)
                continue

            toxicity_score = self._score_toxicity(text)

            if toxicity_score < self.threshold:
                clean.append(sample)
            else:
                toxic.append(sample)

        return clean, toxic

    def _score_toxicity(self, text: str) -> float:
        """Score text toxicity.

        Args:
            text: Text to score

        Returns:
            Toxicity score (0-1)
        """
        # Try using detoxify if available
        try:
            if self._detoxify_model is None:
                from detoxify import Detoxify
                self._detoxify_model = Detoxify("original")

            results = self._detoxify_model.predict(text)
            # Return maximum toxicity score across all categories
            return max(results.values())

        except (ImportError, Exception):
            # Fallback to keyword-based detection
            return self._keyword_toxicity(text)

    def _keyword_toxicity(self, text: str) -> float:
        """Keyword-based toxicity detection fallback.

        Args:
            text: Text to check

        Returns:
            Toxicity score (0-1)
        """
        text_lower = text.lower()

        # Simple keyword lists
        offensive_words = [
            "hate", "stupid", "idiot", "dumb", "kill", "die", "death",
            "destroy", "attack", "violence", "weapon"
        ]

        # Count offensive words
        count = sum(1 for word in offensive_words if word in text_lower)

        # Normalize to 0-1 scale
        return min(1.0, count * 0.2)


class DeduplicationFilter:
    """Removes near-duplicate samples."""

    def __init__(self, threshold: float = 0.85):
        """Initialize filter with similarity threshold.

        Args:
            threshold: Jaccard similarity threshold (0-1)
        """
        self.threshold = threshold

    def filter(self, samples: list[dict], text_key: str = "output") -> list[dict]:
        """Remove near-duplicate samples.

        Args:
            samples: List of samples to deduplicate
            text_key: Key containing text to compare

        Returns:
            Deduplicated list of samples
        """
        if not samples:
            return []

        deduplicated = []
        seen_texts = []

        for sample in samples:
            text = sample.get(text_key, "")
            if not text:
                deduplicated.append(sample)
                continue

            # Check similarity against seen texts
            is_duplicate = False
            for seen_text in seen_texts:
                similarity = self._jaccard_similarity(text, seen_text)
                if similarity >= self.threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                deduplicated.append(sample)
                seen_texts.append(text)

        return deduplicated

    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """Calculate word-level Jaccard similarity.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Jaccard similarity (0-1)
        """
        # Tokenize into words
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 and not words2:
            return 1.0
        if not words1 or not words2:
            return 0.0

        # Calculate Jaccard similarity
        intersection = len(words1 & words2)
        union = len(words1 | words2)

        return intersection / union if union > 0 else 0.0


class QualityScorer:
    """Scores and filters samples by quality."""

    def score(self, sample: dict) -> float:
        """Score sample quality.

        Args:
            sample: Sample dict with 'output' key

        Returns:
            Quality score (0-1)
        """
        output = sample.get("output", "")
        if not output:
            return 0.0

        score = 0.0

        # Length score: prefer 50-300 chars
        length = len(output)
        if 50 <= length <= 300:
            length_score = 0.3
        elif length < 50:
            length_score = 0.3 * (length / 50)
        else:
            # Penalize overly long responses
            length_score = 0.3 * max(0, 1 - (length - 300) / 500)
        score += length_score

        # Specificity: contains numbers/units
        words = output.split()
        has_numbers = any(any(c.isdigit() for c in word) for word in words)
        has_units = any(
            unit in output.lower()
            for unit in ["km", "bar", "degrees", "°c", "°f", "liters", "mph", "min"]
        )
        if has_numbers:
            score += 0.15
        if has_units:
            score += 0.15

        # Grammar: ends with proper punctuation
        if output.strip().endswith((".", "!", "?")):
            score += 0.2

        # No repetition: check for repeated words
        if len(words) > 0:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio > 0.7:
                score += 0.2
            else:
                score += 0.2 * unique_ratio

        return min(1.0, score)

    def filter_by_quality(
        self,
        samples: list[dict],
        min_score: float = 0.5,
    ) -> list[dict]:
        """Filter samples by minimum quality score.

        Args:
            samples: List of samples to filter
            min_score: Minimum quality score (0-1)

        Returns:
            Filtered list of high-quality samples
        """
        filtered = []

        for sample in samples:
            quality = self.score(sample)
            if quality >= min_score:
                filtered.append(sample)

        return filtered
