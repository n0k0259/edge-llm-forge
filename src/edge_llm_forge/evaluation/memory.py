"""Memory profiling for model inference."""

from __future__ import annotations

import tracemalloc
from dataclasses import dataclass
from typing import Callable


@dataclass
class MemoryResult:
    """Memory profiling results."""

    peak_mb: float
    model_size_mb: float
    inference_mb: float


class MemoryProfiler:
    """Profile memory usage during inference."""

    def profile(self, generate_fn: Callable[[str], str], prompt: str) -> MemoryResult:
        """Profile memory usage during inference.

        Args:
            generate_fn: Function that takes a prompt and returns generated text
            prompt: Prompt to use for profiling

        Returns:
            MemoryResult with memory usage statistics
        """
        # Start memory tracking
        tracemalloc.start()

        # Get baseline memory (model loading)
        baseline_current, baseline_peak = tracemalloc.get_traced_memory()

        # Run inference
        generate_fn(prompt)

        # Get peak memory after inference
        current, peak = tracemalloc.get_traced_memory()

        # Stop tracking
        tracemalloc.stop()

        # Convert to MB
        peak_mb = peak / (1024 * 1024)
        model_size_mb = baseline_current / (1024 * 1024)
        inference_mb = (peak - baseline_peak) / (1024 * 1024)

        return MemoryResult(
            peak_mb=peak_mb,
            model_size_mb=model_size_mb,
            inference_mb=inference_mb,
        )
