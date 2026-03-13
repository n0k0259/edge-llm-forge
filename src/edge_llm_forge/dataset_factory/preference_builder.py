"""Build preference pairs for RLHF-style training."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class PreferencePair:
    """Preference pair for RLHF training."""

    prompt: str
    chosen: str
    rejected: str
    chosen_score: float
    rejected_score: float


class PreferenceBuilder:
    """Generates preference pairs from conversations."""

    def __init__(self, min_score_gap: float = 0.2):
        """Initialize builder with minimum score gap.

        Args:
            min_score_gap: Minimum difference between chosen and rejected scores
        """
        self.min_score_gap = min_score_gap

    def build_pairs(self, conversations: list[dict]) -> list[PreferencePair]:
        """Build preference pairs from conversations.

        Args:
            conversations: List of dicts with keys: instruction, input, output

        Returns:
            List of PreferencePair objects
        """
        pairs = []

        for conv in conversations:
            instruction = conv.get("instruction", "")
            input_text = conv.get("input", "")
            output = conv.get("output", "")

            # Create prompt
            prompt = instruction
            if input_text:
                prompt = f"{instruction} {input_text}".strip()

            # Score the original (chosen) response
            chosen_score = self._score_response(output)

            # Generate rejected responses by perturbation
            rejected_responses = self._generate_rejected(output)

            for rejected in rejected_responses:
                rejected_score = self._score_response(rejected)

                # Ensure chosen score is higher by at least min_score_gap
                if chosen_score > rejected_score + self.min_score_gap:
                    pairs.append(
                        PreferencePair(
                            prompt=prompt,
                            chosen=output,
                            rejected=rejected,
                            chosen_score=chosen_score,
                            rejected_score=rejected_score,
                        )
                    )

        return pairs

    def _score_response(self, response: str) -> float:
        """Score response quality using heuristics.

        Args:
            response: Response text to score

        Returns:
            Score between 0 and 1
        """
        score = 0.0

        # Length score (0-0.3): prefer detailed responses
        length = len(response)
        if 50 <= length <= 300:
            length_score = 0.3
        elif length < 50:
            length_score = 0.3 * (length / 50)
        else:
            # Penalize overly long responses
            length_score = 0.3 * max(0, 1 - (length - 300) / 500)
        score += length_score

        # Specificity score (0-0.4): count numbers, units, proper nouns
        specificity_score = 0.0
        words = response.split()

        # Count numbers
        num_count = sum(1 for word in words if any(c.isdigit() for c in word))
        specificity_score += min(0.2, num_count * 0.05)

        # Count potential units and proper nouns (capitalized words)
        units = ["km", "bar", "degrees", "°C", "°F", "liters", "mph", "min", "minutes"]
        unit_count = sum(1 for word in words if any(unit in word.lower() for unit in units))
        specificity_score += min(0.1, unit_count * 0.05)

        # Count capitalized words (potential proper nouns)
        proper_noun_count = sum(
            1 for word in words if word and word[0].isupper() and word not in ["I", "The", "A"]
        )
        specificity_score += min(0.1, proper_noun_count * 0.05)

        score += min(0.4, specificity_score)

        # Helpfulness score (0-0.3): contains action verbs, offers options
        helpfulness_score = 0.0
        action_verbs = ["navigate", "set", "turn", "play", "found", "starting", "will", "can"]
        action_count = sum(1 for verb in action_verbs if verb in response.lower())
        helpfulness_score += min(0.15, action_count * 0.05)

        # Check for questions or options (indicates engagement)
        if "?" in response or "shall" in response.lower() or "would you" in response.lower():
            helpfulness_score += 0.15

        score += min(0.3, helpfulness_score)

        return min(1.0, score)

    def _generate_rejected(self, original: str) -> list[str]:
        """Generate rejected responses by perturbation.

        Args:
            original: Original response text

        Returns:
            List of rejected response variants
        """
        rejected = []

        # Strategy 1: Truncate to first sentence
        sentences = original.split(". ")
        if len(sentences) > 1:
            truncated = sentences[0] + "."
            if truncated != original:
                rejected.append(truncated)

        # Strategy 2: Generic unhelpful response
        rejected.append("I'm not sure about that.")

        # Strategy 3: Off-topic response
        rejected.append("The weather is nice today.")

        return rejected
