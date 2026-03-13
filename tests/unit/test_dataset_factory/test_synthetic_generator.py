"""Tests for SyntheticGenerator."""

from __future__ import annotations

import pytest

from edge_llm_forge.config import SyntheticDomain
from edge_llm_forge.dataset_factory import SyntheticGenerator


def test_generate_produces_correct_count():
    """Test generate produces correct count per domain."""
    generator = SyntheticGenerator(seed=42)
    domains = [SyntheticDomain.NAVIGATION, SyntheticDomain.CLIMATE]
    n_per_domain = 10

    samples = generator.generate(domains, n_per_domain)

    # Should produce n_per_domain * len(domains) samples
    assert len(samples) == n_per_domain * len(domains)


def test_generate_all_domains():
    """Test generate works with all 4 domains."""
    generator = SyntheticGenerator(seed=42)
    domains = list(SyntheticDomain)
    n_per_domain = 5

    samples = generator.generate(domains, n_per_domain)

    assert len(samples) == n_per_domain * len(domains)


def test_samples_have_required_keys():
    """Test all samples have required keys."""
    generator = SyntheticGenerator(seed=42)
    domains = [SyntheticDomain.NAVIGATION]

    samples = generator.generate(domains, n_per_domain=3)

    for sample in samples:
        assert "instruction" in sample
        assert "input" in sample
        assert "output" in sample
        assert "domain" in sample
        assert "metadata" in sample


def test_navigation_domain_produces_valid_output():
    """Test NAVIGATION domain produces valid instruction/output."""
    generator = SyntheticGenerator(seed=42)
    samples = generator.generate([SyntheticDomain.NAVIGATION], n_per_domain=10)

    for sample in samples:
        assert sample["domain"] == "navigation"
        assert len(sample["instruction"]) > 0
        assert len(sample["output"]) > 0

        # Should contain navigation-related keywords
        text = (sample["instruction"] + " " + sample["output"]).lower()
        navigation_keywords = ["navigate", "route", "destination", "traffic", "km", "eta", "fastest", "nearest", "arrive", "location", "address", "parking", "road", "street"]
        assert any(keyword in text for keyword in navigation_keywords)


def test_climate_domain_produces_valid_output():
    """Test CLIMATE domain produces valid instruction/output."""
    generator = SyntheticGenerator(seed=42)
    samples = generator.generate([SyntheticDomain.CLIMATE], n_per_domain=10)

    for sample in samples:
        assert sample["domain"] == "climate"
        assert len(sample["instruction"]) > 0
        assert len(sample["output"]) > 0

        # Should contain climate-related keywords
        text = (sample["instruction"] + " " + sample["output"]).lower()
        climate_keywords = ["temperature", "climate", "heat", "cool", "fan", "ac", "degrees", "cabin", "ventilation", "defogger", "°c", "seat", "auto"]
        assert any(keyword in text for keyword in climate_keywords)


def test_media_domain_produces_valid_output():
    """Test MEDIA domain produces valid instruction/output."""
    generator = SyntheticGenerator(seed=42)
    samples = generator.generate([SyntheticDomain.MEDIA], n_per_domain=10)

    for sample in samples:
        assert sample["domain"] == "media"
        assert len(sample["instruction"]) > 0
        assert len(sample["output"]) > 0

        # Should contain media-related keywords
        text = (sample["instruction"] + " " + sample["output"]).lower()
        media_keywords = ["play", "song", "music", "radio", "volume", "playlist", "podcast", "skip", "pause", "audio", "bluetooth", "track", "artist", "album"]
        assert any(keyword in text for keyword in media_keywords)


def test_vehicle_status_domain_produces_valid_output():
    """Test VEHICLE_STATUS domain produces valid instruction/output."""
    generator = SyntheticGenerator(seed=42)
    samples = generator.generate([SyntheticDomain.VEHICLE_STATUS], n_per_domain=10)

    for sample in samples:
        assert sample["domain"] == "vehicle_status"
        assert len(sample["instruction"]) > 0
        assert len(sample["output"]) > 0

        # Should contain vehicle status keywords
        text = (sample["instruction"] + " " + sample["output"]).lower()
        status_keywords = ["tire", "fuel", "battery", "oil", "mileage", "pressure", "door", "lock", "service", "diagnostic", "headlight", "trunk", "range", "consumption", "washer", "temperature", "outside", "engine", "vehicle", "security", "normal", "level", "liters"]
        assert any(keyword in text for keyword in status_keywords)


def test_reproducibility_with_same_seed():
    """Test reproducibility with same seed."""
    gen1 = SyntheticGenerator(seed=42)
    gen2 = SyntheticGenerator(seed=42)

    domains = [SyntheticDomain.NAVIGATION, SyntheticDomain.CLIMATE]

    samples1 = gen1.generate(domains, n_per_domain=5)
    samples2 = gen2.generate(domains, n_per_domain=5)

    assert len(samples1) == len(samples2)

    for s1, s2 in zip(samples1, samples2):
        assert s1["instruction"] == s2["instruction"]
        assert s1["output"] == s2["output"]
        assert s1["domain"] == s2["domain"]


def test_different_seeds_produce_different_output():
    """Test different seeds produce different output."""
    gen1 = SyntheticGenerator(seed=42)
    gen2 = SyntheticGenerator(seed=123)

    domains = [SyntheticDomain.NAVIGATION]

    samples1 = gen1.generate(domains, n_per_domain=10)
    samples2 = gen2.generate(domains, n_per_domain=10)

    # At least some samples should be different
    different_count = sum(
        1 for s1, s2 in zip(samples1, samples2)
        if s1["instruction"] != s2["instruction"] or s1["output"] != s2["output"]
    )

    assert different_count > 0


def test_metadata_contains_template():
    """Test metadata contains template information."""
    generator = SyntheticGenerator(seed=42)
    samples = generator.generate([SyntheticDomain.NAVIGATION], n_per_domain=5)

    for sample in samples:
        assert "template" in sample["metadata"]
        assert len(sample["metadata"]["template"]) > 0


def test_placeholders_are_filled():
    """Test placeholders in templates are filled."""
    generator = SyntheticGenerator(seed=42)
    samples = generator.generate([SyntheticDomain.NAVIGATION], n_per_domain=20)

    for sample in samples:
        # Should not contain unfilled placeholders
        text = sample["instruction"] + " " + sample["output"]
        assert "{" not in text
        assert "}" not in text


def test_responses_contain_specific_values():
    """Test responses contain specific values like numbers and units."""
    generator = SyntheticGenerator(seed=42)
    samples = generator.generate([SyntheticDomain.VEHICLE_STATUS], n_per_domain=20)

    # At least some responses should have specific numeric values
    specific_count = 0
    for sample in samples:
        if any(c.isdigit() for c in sample["output"]):
            specific_count += 1

    # Most samples should have numeric details
    assert specific_count >= len(samples) * 0.5


def test_empty_domains_list():
    """Test with empty domains list."""
    generator = SyntheticGenerator(seed=42)
    samples = generator.generate([], n_per_domain=10)
    assert samples == []


def test_input_field_is_empty():
    """Test input field is empty for synthetic samples."""
    generator = SyntheticGenerator(seed=42)
    samples = generator.generate([SyntheticDomain.NAVIGATION], n_per_domain=5)

    for sample in samples:
        assert sample["input"] == ""


def test_default_seed():
    """Test default seed is 42."""
    generator = SyntheticGenerator()
    assert generator.seed == 42
