"""Dataset mixing and curriculum learning utilities."""

from __future__ import annotations

import random


class DatasetMixer:
    """Mixes multiple datasets with configurable weights."""

    def __init__(self, seed: int = 42):
        """Initialize mixer with random seed.

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        self.rng = random.Random(seed)

    def mix(
        self,
        sources: dict[str, list[dict]],
        weights: dict[str, float],
        total: int,
    ) -> list[dict]:
        """Mix datasets with specified weights.

        Args:
            sources: Dict mapping source names to sample lists
            weights: Dict mapping source names to weights (should sum to 1.0)
            total: Total number of samples to generate

        Returns:
            Mixed dataset with _source key added to each sample
        """
        # Normalize weights
        weight_sum = sum(weights.values())
        normalized_weights = {k: v / weight_sum for k, v in weights.items()}

        # Calculate samples per source
        samples_per_source = {}
        remaining = total

        for source, weight in normalized_weights.items():
            if source not in sources:
                continue

            # Calculate target count
            target = int(total * weight)
            # Don't exceed available samples
            available = len(sources[source])
            count = min(target, available, remaining)

            samples_per_source[source] = count
            remaining -= count

        # Collect samples from each source
        mixed = []
        for source, count in samples_per_source.items():
            source_samples = sources[source]

            # Sample with or without replacement depending on availability
            if count <= len(source_samples):
                selected = self.rng.sample(source_samples, count)
            else:
                # Need replacement if requesting more than available
                selected = self.rng.choices(source_samples, k=count)

            # Add source tag
            for sample in selected:
                tagged = sample.copy()
                tagged["_source"] = source
                mixed.append(tagged)

        # Shuffle the mixed dataset
        self.rng.shuffle(mixed)

        return mixed

    def curriculum_mix(
        self,
        sources: dict[str, list[dict]],
        schedule: list[dict[str, float]],
        steps_per_stage: int,
    ) -> list[dict]:
        """Mix datasets with curriculum learning schedule.

        Args:
            sources: Dict mapping source names to sample lists
            schedule: List of weight dicts, one per curriculum stage
            steps_per_stage: Number of samples per stage

        Returns:
            Mixed dataset following curriculum schedule
        """
        curriculum_data = []

        for stage_idx, stage_weights in enumerate(schedule):
            stage_samples = self.mix(sources, stage_weights, steps_per_stage)

            # Add curriculum metadata
            for sample in stage_samples:
                sample["_curriculum_stage"] = stage_idx

            curriculum_data.extend(stage_samples)

        return curriculum_data
