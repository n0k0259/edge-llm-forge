"""Latency profiling for model inference."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Callable


@dataclass
class LatencyResult:
    """Latency profiling results."""

    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    tokens_per_second: float
    num_samples: int


class LatencyProfiler:
    """Profile model inference latency."""

    def __init__(self, num_samples: int = 50, warmup: int = 5):
        """Initialize latency profiler.

        Args:
            num_samples: Number of samples to profile
            warmup: Number of warmup runs before profiling
        """
        self.num_samples = num_samples
        self.warmup = warmup

    def profile(
        self, generate_fn: Callable[[str], str], prompts: list[str]
    ) -> LatencyResult:
        """Profile inference latency.

        Args:
            generate_fn: Function that takes a prompt and returns generated text
            prompts: List of prompts to profile

        Returns:
            LatencyResult with percentiles and throughput
        """
        if len(prompts) < self.num_samples:
            raise ValueError(
                f"Need at least {self.num_samples} prompts, got {len(prompts)}"
            )

        latencies_ms = []
        total_tokens = 0

        # Warmup runs
        for i in range(min(self.warmup, len(prompts))):
            generate_fn(prompts[i])

        # Profile runs
        for i in range(self.warmup, self.warmup + self.num_samples):
            prompt = prompts[i]

            start = time.perf_counter()
            output = generate_fn(prompt)
            end = time.perf_counter()

            latency_ms = (end - start) * 1000
            latencies_ms.append(latency_ms)

            # Estimate tokens (rough approximation: ~4 chars per token)
            total_tokens += len(output) // 4

        # Calculate percentiles
        sorted_latencies = sorted(latencies_ms)
        n = len(sorted_latencies)

        p50_idx = int(n * 0.50)
        p95_idx = int(n * 0.95)
        p99_idx = int(n * 0.99)

        mean_ms = statistics.mean(latencies_ms)
        p50_ms = sorted_latencies[p50_idx]
        p95_ms = sorted_latencies[min(p95_idx, n - 1)]
        p99_ms = sorted_latencies[min(p99_idx, n - 1)]

        # Calculate throughput
        total_time_s = sum(latencies_ms) / 1000
        tokens_per_second = total_tokens / total_time_s if total_time_s > 0 else 0.0

        return LatencyResult(
            mean_ms=mean_ms,
            p50_ms=p50_ms,
            p95_ms=p95_ms,
            p99_ms=p99_ms,
            tokens_per_second=tokens_per_second,
            num_samples=self.num_samples,
        )
