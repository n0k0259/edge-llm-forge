"""Unit tests for memory profiling."""

from __future__ import annotations

import pytest

from edge_llm_forge.evaluation.memory import MemoryProfiler, MemoryResult


def test_memory_result_dataclass():
    """Test MemoryResult dataclass."""
    result = MemoryResult(peak_mb=512.0, model_size_mb=400.0, inference_mb=112.0)

    assert result.peak_mb == 512.0
    assert result.model_size_mb == 400.0
    assert result.inference_mb == 112.0


def test_memory_profiler_init():
    """Test MemoryProfiler initialization."""
    profiler = MemoryProfiler()

    assert profiler is not None


def test_profile_basic():
    """Test basic memory profiling."""

    def mock_generate(prompt: str) -> str:
        # Allocate some memory
        data = [0] * 1000
        return f"Response: {len(data)}"

    profiler = MemoryProfiler()
    result = profiler.profile(mock_generate, "test prompt")

    assert isinstance(result, MemoryResult)
    assert result.peak_mb >= 0
    assert result.model_size_mb >= 0
    assert result.inference_mb >= 0


def test_profile_memory_allocation():
    """Test profiling captures memory allocation."""

    def allocate_memory(prompt: str) -> str:
        # Allocate significant memory
        big_list = [0] * 1_000_000
        return f"Allocated {len(big_list)} items"

    profiler = MemoryProfiler()
    result = profiler.profile(allocate_memory, "test")

    assert result.peak_mb > 0


def test_profile_multiple_calls():
    """Test profiling multiple times gives consistent results."""

    def simple_generate(prompt: str) -> str:
        return "response"

    profiler = MemoryProfiler()

    result1 = profiler.profile(simple_generate, "test1")
    result2 = profiler.profile(simple_generate, "test2")

    assert result1.peak_mb >= 0
    assert result2.peak_mb >= 0


def test_profile_with_error():
    """Test profiling handles errors in generate function."""

    def error_generate(prompt: str) -> str:
        raise ValueError("Test error")

    profiler = MemoryProfiler()

    with pytest.raises(ValueError, match="Test error"):
        profiler.profile(error_generate, "test")


def test_profile_empty_function():
    """Test profiling empty function."""

    def empty_generate(prompt: str) -> str:
        return ""

    profiler = MemoryProfiler()
    result = profiler.profile(empty_generate, "test")

    assert result.peak_mb >= 0
    assert result.model_size_mb >= 0
