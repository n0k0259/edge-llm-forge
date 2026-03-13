"""Unit tests for latency profiling."""

from __future__ import annotations

import time

import pytest

from edge_llm_forge.evaluation.latency import LatencyProfiler, LatencyResult


def test_latency_result_dataclass():
    """Test LatencyResult dataclass."""
    result = LatencyResult(
        mean_ms=100.0,
        p50_ms=95.0,
        p95_ms=150.0,
        p99_ms=200.0,
        tokens_per_second=50.0,
        num_samples=50,
    )

    assert result.mean_ms == 100.0
    assert result.p50_ms == 95.0
    assert result.p95_ms == 150.0
    assert result.p99_ms == 200.0
    assert result.tokens_per_second == 50.0
    assert result.num_samples == 50


def test_latency_profiler_init():
    """Test LatencyProfiler initialization."""
    profiler = LatencyProfiler(num_samples=100, warmup=10)

    assert profiler.num_samples == 100
    assert profiler.warmup == 10


def test_latency_profiler_defaults():
    """Test LatencyProfiler default values."""
    profiler = LatencyProfiler()

    assert profiler.num_samples == 50
    assert profiler.warmup == 5


def test_profile_with_mock_function():
    """Test profiling with mock generate function."""

    def mock_generate(prompt: str) -> str:
        time.sleep(0.001)  # 1ms
        return f"Response to: {prompt}"

    profiler = LatencyProfiler(num_samples=10, warmup=2)
    prompts = [f"prompt_{i}" for i in range(20)]

    result = profiler.profile(mock_generate, prompts)

    assert isinstance(result, LatencyResult)
    assert result.num_samples == 10
    assert result.mean_ms > 0
    assert result.p50_ms > 0
    assert result.p95_ms > 0
    assert result.p99_ms > 0
    assert result.tokens_per_second > 0


def test_profile_percentiles():
    """Test percentile calculations are correct."""
    call_count = [0]

    def variable_latency(prompt: str) -> str:
        # Create predictable latency pattern
        latencies = [0.001, 0.002, 0.003, 0.004, 0.005] * 10
        idx = call_count[0]
        if idx < len(latencies):
            time.sleep(latencies[idx])
        call_count[0] += 1
        return "response"

    profiler = LatencyProfiler(num_samples=50, warmup=0)
    prompts = ["prompt"] * 50

    result = profiler.profile(variable_latency, prompts)

    # P50 should be less than P95, which should be less than P99
    assert result.p50_ms < result.p95_ms
    assert result.p95_ms <= result.p99_ms


def test_profile_not_enough_prompts():
    """Test error when not enough prompts provided."""

    def mock_generate(prompt: str) -> str:
        return "response"

    profiler = LatencyProfiler(num_samples=10)
    prompts = ["prompt1", "prompt2"]  # Only 2 prompts, need 10

    with pytest.raises(ValueError, match="Need at least 10 prompts"):
        profiler.profile(mock_generate, prompts)


def test_profile_exact_prompts():
    """Test profiling with exact number of prompts."""

    def mock_generate(prompt: str) -> str:
        return "response"

    profiler = LatencyProfiler(num_samples=5, warmup=0)
    prompts = ["prompt"] * 5

    result = profiler.profile(mock_generate, prompts)

    assert result.num_samples == 5


def test_profile_warmup_runs():
    """Test warmup runs are executed before profiling."""
    calls = []

    def track_calls(prompt: str) -> str:
        calls.append(prompt)
        return "response"

    profiler = LatencyProfiler(num_samples=5, warmup=3)
    prompts = [f"prompt_{i}" for i in range(10)]

    profiler.profile(track_calls, prompts)

    # Should have warmup + num_samples calls
    assert len(calls) == 3 + 5


def test_profile_tokens_per_second():
    """Test tokens per second calculation."""

    def mock_generate(prompt: str) -> str:
        time.sleep(0.001)
        return "a" * 100  # 100 chars = ~25 tokens

    profiler = LatencyProfiler(num_samples=10, warmup=0)
    prompts = ["prompt"] * 10

    result = profiler.profile(mock_generate, prompts)

    assert result.tokens_per_second > 0


def test_profile_fast_function():
    """Test profiling very fast function."""

    def fast_generate(prompt: str) -> str:
        return "quick response"

    profiler = LatencyProfiler(num_samples=10, warmup=2)
    prompts = ["prompt"] * 20

    result = profiler.profile(fast_generate, prompts)

    assert result.mean_ms >= 0
    assert result.num_samples == 10
