"""Unit tests for PEFT configuration utilities."""

from __future__ import annotations

import pytest

from edge_llm_forge.config import LoRAConfig
from edge_llm_forge.training.peft_config import get_lora_config, get_target_modules


def test_get_lora_config():
    """Test LoRA config conversion to dict."""
    config = LoRAConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )

    result = get_lora_config(config)

    assert result["r"] == 8
    assert result["lora_alpha"] == 16
    assert result["lora_dropout"] == 0.05
    assert result["target_modules"] == ["q_proj", "v_proj"]
    assert result["task_type"] == "CAUSAL_LM"


def test_get_lora_config_defaults():
    """Test LoRA config with defaults."""
    config = LoRAConfig()
    result = get_lora_config(config)

    assert "r" in result
    assert "lora_alpha" in result
    assert "target_modules" in result
    assert isinstance(result["target_modules"], list)


def test_get_target_modules_qwen():
    """Test target modules for Qwen model."""
    modules = get_target_modules("Qwen/Qwen2-0.5B")

    assert modules == ["q_proj", "v_proj"]


def test_get_target_modules_phi():
    """Test target modules for Phi model."""
    modules = get_target_modules("microsoft/Phi-3-mini-4k-instruct")

    assert modules == ["qkv_proj", "o_proj"]


def test_get_target_modules_gemma():
    """Test target modules for Gemma model."""
    modules = get_target_modules("google/gemma-2b")

    assert modules == ["q_proj", "v_proj"]


def test_get_target_modules_unknown():
    """Test target modules for unknown model falls back to default."""
    modules = get_target_modules("unknown/model-name")

    assert modules == ["q_proj", "v_proj"]


def test_get_target_modules_partial_match():
    """Test target modules with partial model name match."""
    modules = get_target_modules("custom-qwen2-finetuned")

    assert modules == ["q_proj", "v_proj"]


def test_get_target_modules_case_insensitive():
    """Test target modules with case insensitive matching."""
    modules = get_target_modules("QWEN/QWEN2-0.5B")

    assert modules == ["q_proj", "v_proj"]
