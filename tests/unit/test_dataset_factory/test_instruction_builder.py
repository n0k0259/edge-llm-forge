"""Tests for InstructionBuilder."""

from __future__ import annotations

import pytest

from edge_llm_forge.config import InstructionFormat
from edge_llm_forge.dataset_factory import InstructionBuilder


def test_alpaca_format_preserves_structure(automotive_conversations):
    """Test Alpaca format preserves original structure."""
    builder = InstructionBuilder(format=InstructionFormat.ALPACA)
    result = builder.build(automotive_conversations)

    assert len(result) == len(automotive_conversations)

    for original, formatted in zip(automotive_conversations, result):
        assert formatted["instruction"] == original["instruction"]
        assert formatted["input"] == original["input"]
        assert formatted["output"] == original["output"]


def test_chatml_format_produces_messages(automotive_conversations):
    """Test ChatML format produces correct message list."""
    builder = InstructionBuilder(format=InstructionFormat.CHATML)
    result = builder.build(automotive_conversations)

    assert len(result) == len(automotive_conversations)

    for formatted in result:
        assert "messages" in formatted
        messages = formatted["messages"]

        # Check structure
        assert len(messages) == 3
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "You are a helpful in-car assistant."
        assert messages[1]["role"] == "user"
        assert messages[2]["role"] == "assistant"

        # User message should contain instruction
        assert len(messages[1]["content"]) > 0
        assert len(messages[2]["content"]) > 0


def test_chatml_format_combines_instruction_and_input():
    """Test ChatML format combines instruction and input."""
    builder = InstructionBuilder(format=InstructionFormat.CHATML)

    conv = {
        "instruction": "Navigate to",
        "input": "the nearest gas station",
        "output": "Navigating to Shell station.",
    }

    result = builder.build_single(conv)
    messages = result["messages"]

    user_content = messages[1]["content"]
    assert "Navigate to" in user_content
    assert "the nearest gas station" in user_content


def test_chatml_format_handles_empty_input():
    """Test ChatML format with empty input field."""
    builder = InstructionBuilder(format=InstructionFormat.CHATML)

    conv = {
        "instruction": "What is the tire pressure?",
        "input": "",
        "output": "All tires are normal.",
    }

    result = builder.build_single(conv)
    messages = result["messages"]

    # Should only contain instruction, not empty input
    assert messages[1]["content"] == "What is the tire pressure?"


def test_vicuna_format_produces_correct_string(automotive_conversations):
    """Test Vicuna format produces correct string."""
    builder = InstructionBuilder(format=InstructionFormat.VICUNA)
    result = builder.build(automotive_conversations)

    assert len(result) == len(automotive_conversations)

    for original, formatted in zip(automotive_conversations, result):
        assert "text" in formatted
        text = formatted["text"]

        # Check format
        assert text.startswith("USER: ")
        assert "\nASSISTANT: " in text

        # Check content
        assert original["instruction"] in text
        assert original["output"] in text


def test_vicuna_format_combines_instruction_and_input():
    """Test Vicuna format combines instruction and input."""
    builder = InstructionBuilder(format=InstructionFormat.VICUNA)

    conv = {
        "instruction": "Play",
        "input": "my favorite playlist",
        "output": "Playing your favorites.",
    }

    result = builder.build_single(conv)
    text = result["text"]

    assert text == "USER: Play my favorite playlist\nASSISTANT: Playing your favorites."


def test_build_single_with_automotive_conversations(automotive_conversations):
    """Test build_single method with automotive conversations."""
    builder = InstructionBuilder(format=InstructionFormat.CHATML)

    for conv in automotive_conversations:
        result = builder.build_single(conv)
        assert "messages" in result
        assert len(result["messages"]) == 3


def test_invalid_format_raises_error():
    """Test invalid format raises ValueError."""
    builder = InstructionBuilder(format=InstructionFormat.ALPACA)
    builder.format = "invalid_format"

    with pytest.raises(ValueError, match="Unsupported format"):
        builder.build_single({"instruction": "test", "input": "", "output": "test"})


def test_empty_conversations_list():
    """Test with empty conversations list."""
    builder = InstructionBuilder(format=InstructionFormat.CHATML)
    result = builder.build([])
    assert result == []


def test_default_format_is_chatml():
    """Test default format is ChatML."""
    builder = InstructionBuilder()
    assert builder.format == InstructionFormat.CHATML
