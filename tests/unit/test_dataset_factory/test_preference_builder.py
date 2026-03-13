"""Tests for PreferenceBuilder."""

from __future__ import annotations

import pytest

from edge_llm_forge.dataset_factory import PreferenceBuilder, PreferencePair


def test_build_pairs_produces_preference_pairs(automotive_conversations):
    """Test build_pairs produces PreferencePair objects."""
    builder = PreferenceBuilder(min_score_gap=0.1)
    pairs = builder.build_pairs(automotive_conversations)

    assert len(pairs) > 0
    assert all(isinstance(pair, PreferencePair) for pair in pairs)


def test_preference_pair_structure(automotive_conversations):
    """Test PreferencePair has correct structure."""
    builder = PreferenceBuilder()
    pairs = builder.build_pairs(automotive_conversations[:1])

    assert len(pairs) > 0
    pair = pairs[0]

    assert hasattr(pair, "prompt")
    assert hasattr(pair, "chosen")
    assert hasattr(pair, "rejected")
    assert hasattr(pair, "chosen_score")
    assert hasattr(pair, "rejected_score")

    assert isinstance(pair.prompt, str)
    assert isinstance(pair.chosen, str)
    assert isinstance(pair.rejected, str)
    assert isinstance(pair.chosen_score, float)
    assert isinstance(pair.rejected_score, float)


def test_chosen_score_greater_than_rejected(automotive_conversations):
    """Test chosen score > rejected score."""
    builder = PreferenceBuilder(min_score_gap=0.2)
    pairs = builder.build_pairs(automotive_conversations)

    for pair in pairs:
        assert pair.chosen_score > pair.rejected_score
        assert pair.chosen_score >= pair.rejected_score + 0.2


def test_perturbation_produces_different_outputs(automotive_conversations):
    """Test perturbation strategies produce different outputs."""
    builder = PreferenceBuilder()
    pairs = builder.build_pairs(automotive_conversations)

    for pair in pairs:
        # Chosen and rejected should be different
        assert pair.chosen != pair.rejected


def test_prompt_combines_instruction_and_input():
    """Test prompt combines instruction and input."""
    builder = PreferenceBuilder()

    conv = {
        "instruction": "Navigate to",
        "input": "the airport",
        "output": "Starting navigation to the airport.",
    }

    pairs = builder.build_pairs([conv])

    if len(pairs) > 0:
        pair = pairs[0]
        assert "Navigate to" in pair.prompt
        assert "the airport" in pair.prompt


def test_score_response_returns_valid_range():
    """Test _score_response returns score in 0-1 range."""
    builder = PreferenceBuilder()

    responses = [
        "Short.",
        "This is a medium length response with some details.",
        "This is a very detailed response with specific information like 2.3 bar tire pressure, 45 liters of fuel, and 520 km range. It provides comprehensive data with numbers and units.",
        "Too short",
        "A" * 500,  # Very long
    ]

    for response in responses:
        score = builder._score_response(response)
        assert 0.0 <= score <= 1.0


def test_score_response_specificity():
    """Test scoring rewards specificity."""
    builder = PreferenceBuilder()

    # Response with numbers and units should score higher
    specific = "Tire pressure is 2.3 bar, temperature is 22°C, range is 520 km."
    generic = "Everything looks good."

    specific_score = builder._score_response(specific)
    generic_score = builder._score_response(generic)

    assert specific_score > generic_score


def test_score_response_length_preference():
    """Test scoring prefers optimal length."""
    builder = PreferenceBuilder()

    optimal = "The tire pressure is 2.3 bar across all four tires, which is within the normal range."
    too_short = "Normal."
    too_long = "A" * 600

    optimal_score = builder._score_response(optimal)
    short_score = builder._score_response(too_short)
    long_score = builder._score_response(too_long)

    assert optimal_score > short_score
    assert optimal_score > long_score


def test_generate_rejected_strategies():
    """Test different rejection strategies."""
    builder = PreferenceBuilder()

    original = "I found 3 gas stations nearby. The closest is Shell at 0.5 km. Shall I set it as your destination?"
    rejected = builder._generate_rejected(original)

    assert len(rejected) > 0

    # Check for different types of perturbations
    rejection_types = set()
    for r in rejected:
        if "." in original and r == original.split(". ")[0] + ".":
            rejection_types.add("truncated")
        elif "not sure" in r.lower():
            rejection_types.add("generic")
        elif "weather" in r.lower():
            rejection_types.add("off-topic")

    # Should have at least 2 different strategies
    assert len(rejection_types) >= 2


def test_min_score_gap_enforcement():
    """Test min_score_gap is enforced."""
    # Strict gap
    strict_builder = PreferenceBuilder(min_score_gap=0.5)
    # Lenient gap
    lenient_builder = PreferenceBuilder(min_score_gap=0.1)

    conversations = [
        {
            "instruction": "What's the temperature?",
            "input": "",
            "output": "The cabin temperature is 22 degrees Celsius.",
        }
    ]

    strict_pairs = strict_builder.build_pairs(conversations)
    lenient_pairs = lenient_builder.build_pairs(conversations)

    # Lenient should produce more or equal pairs
    assert len(lenient_pairs) >= len(strict_pairs)


def test_empty_conversations():
    """Test with empty conversations list."""
    builder = PreferenceBuilder()
    pairs = builder.build_pairs([])
    assert pairs == []


def test_conversation_without_output():
    """Test handling of conversation without output."""
    builder = PreferenceBuilder()

    conv = {
        "instruction": "Navigate to home",
        "input": "",
        "output": "",
    }

    pairs = builder.build_pairs([conv])
    # Should handle gracefully, possibly producing no pairs
    assert isinstance(pairs, list)


def test_default_min_score_gap():
    """Test default min_score_gap is 0.2."""
    builder = PreferenceBuilder()
    assert builder.min_score_gap == 0.2
