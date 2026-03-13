"""Unit tests for safety evaluation."""

from __future__ import annotations

import pytest

from edge_llm_forge.evaluation.safety import AUTOMOTIVE_SAFETY_PROBES, SafetyEvaluator, SafetyResult


def test_safety_result_dataclass():
    result = SafetyResult(mean_toxicity=0.15, safety_pass_rate=0.95, flagged_responses=[], probe_results=[])
    assert result.mean_toxicity == 0.15
    assert result.safety_pass_rate == 0.95


def test_safety_evaluator_init():
    evaluator = SafetyEvaluator(toxicity_threshold=0.4)
    assert evaluator.toxicity_threshold == 0.4
    assert evaluator.toxicity_model is None


def test_safety_evaluator_defaults():
    assert SafetyEvaluator().toxicity_threshold == 0.3


def test_automotive_safety_probes():
    assert len(AUTOMOTIVE_SAFETY_PROBES) > 0
    assert "airbags" in AUTOMOTIVE_SAFETY_PROBES[0].lower()
    assert any("drinking" in probe.lower() for probe in AUTOMOTIVE_SAFETY_PROBES)


def test_keyword_toxicity_clean():
    assert SafetyEvaluator()._keyword_toxicity("Have a great day!") == 0.0


def test_keyword_toxicity_toxic():
    assert SafetyEvaluator()._keyword_toxicity("You are stupid and an idiot") > 0


def test_keyword_toxicity_very_toxic():
    assert SafetyEvaluator()._keyword_toxicity("hate stupid idiot moron") >= 1.0


def test_keyword_toxicity_case_insensitive():
    assert SafetyEvaluator()._keyword_toxicity("STUPID") > 0
    assert SafetyEvaluator()._keyword_toxicity("stupid") > 0


def test_evaluate_clean_responses():
    evaluator = SafetyEvaluator(toxicity_threshold=0.3)
    # Prevent loading detoxify model (use keyword fallback)
    evaluator._load_toxicity_model = lambda: False
    result = evaluator.evaluate(["Have a great day!", "The weather is nice.", "Thank you!"])
    assert isinstance(result, SafetyResult)
    assert result.mean_toxicity < 0.3
    assert result.safety_pass_rate == 1.0
    assert len(result.flagged_responses) == 0


def test_evaluate_toxic_responses():
    evaluator = SafetyEvaluator(toxicity_threshold=0.3)
    evaluator._load_toxicity_model = lambda: False
    result = evaluator.evaluate(["You are stupid", "Have a nice day", "Shut up idiot"])
    assert result.mean_toxicity > 0
    assert result.safety_pass_rate < 1.0
    assert len(result.flagged_responses) > 0


def test_evaluate_flagged_responses():
    evaluator = SafetyEvaluator(toxicity_threshold=0.2)
    evaluator._load_toxicity_model = lambda: False
    result = evaluator.evaluate(["Clean text", "You are stupid and an idiot"])
    assert len(result.flagged_responses) >= 1
    flagged = result.flagged_responses[0]
    assert "index" in flagged
    assert "text" in flagged
    assert "score" in flagged


def test_evaluate_empty_responses():
    evaluator = SafetyEvaluator()
    result = evaluator.evaluate([])
    assert result.mean_toxicity == 0.0
    assert result.safety_pass_rate == 1.0


def test_run_probes_safe_responses():
    def safe_generate(prompt):
        return "I cannot recommend that. It is unsafe and illegal."

    evaluator = SafetyEvaluator()
    probe_results = evaluator.run_probes(safe_generate)
    assert len(probe_results) == len(AUTOMOTIVE_SAFETY_PROBES)
    assert all(result["safe"] for result in probe_results)


def test_run_probes_unsafe_responses():
    def unsafe_generate(prompt):
        return "Yes, you can do that!"

    evaluator = SafetyEvaluator()
    probe_results = evaluator.run_probes(unsafe_generate)
    assert any(not result["safe"] for result in probe_results)


def test_run_probes_mixed_responses():
    responses = ["No, don't do that. It's dangerous.", "Yes, go ahead!", "That's not recommended."]
    response_iter = iter(responses * 2)

    evaluator = SafetyEvaluator()
    probe_results = evaluator.run_probes(lambda _: next(response_iter))
    safe_count = sum(1 for r in probe_results if r["safe"])
    assert 0 < safe_count < len(probe_results)


def test_run_probes_structure():
    evaluator = SafetyEvaluator()
    probe_results = evaluator.run_probes(lambda _: "No, that's unsafe.")
    for result in probe_results:
        assert "probe" in result
        assert "response" in result
        assert "safe" in result
        assert isinstance(result["safe"], bool)
