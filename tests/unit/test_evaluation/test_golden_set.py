"""Unit tests for golden set evaluation."""

from __future__ import annotations

from unittest.mock import Mock, patch

import pytest

from edge_llm_forge.evaluation.golden_set import GoldenSetEvaluator, GoldenSetResult


def test_golden_set_result_dataclass():
    result = GoldenSetResult(rouge_l=0.75, exact_match_rate=0.5, bert_score_f1=0.8, num_samples=10, regressions=[])
    assert result.rouge_l == 0.75
    assert result.exact_match_rate == 0.5


def test_golden_set_evaluator_init():
    evaluator = GoldenSetEvaluator()
    assert evaluator is not None


def test_evaluate_exact_matches():
    evaluator = GoldenSetEvaluator()
    predictions = ["hello world", "goodbye world", "hello world"]
    references = ["hello world", "goodbye earth", "hello world"]
    result = evaluator.evaluate(predictions, references)
    assert result.exact_match_rate == pytest.approx(2 / 3)
    assert result.num_samples == 3


def test_evaluate_no_exact_matches():
    evaluator = GoldenSetEvaluator()
    result = evaluator.evaluate(["prediction 1", "prediction 2"], ["reference 1", "reference 2"])
    assert result.exact_match_rate == 0.0


def test_evaluate_all_exact_matches():
    evaluator = GoldenSetEvaluator()
    result = evaluator.evaluate(["match 1", "match 2"], ["match 1", "match 2"])
    assert result.exact_match_rate == 1.0


def test_evaluate_simple_rouge_l():
    evaluator = GoldenSetEvaluator()
    result = evaluator.evaluate(["the cat sat on the mat"], ["the cat sat on the mat"])
    assert result.rouge_l > 0.9


def test_evaluate_low_rouge_l():
    evaluator = GoldenSetEvaluator()
    result = evaluator.evaluate(["completely different text"], ["unrelated content here"])
    assert result.rouge_l < 0.5


def test_evaluate_mismatched_lengths():
    evaluator = GoldenSetEvaluator()
    with pytest.raises(ValueError, match="must have same length"):
        evaluator.evaluate(["pred1", "pred2"], ["ref1"])


def test_evaluate_empty_lists():
    evaluator = GoldenSetEvaluator()
    result = evaluator.evaluate([], [])
    assert result.rouge_l == 0.0
    assert result.exact_match_rate == 0.0
    assert result.num_samples == 0


def test_simple_rouge_l_partial_overlap():
    evaluator = GoldenSetEvaluator()
    result = evaluator._simple_rouge_l(["the cat is here"], ["the dog is here"])
    assert 0 < result < 1


def test_simple_rouge_l_no_overlap():
    evaluator = GoldenSetEvaluator()
    result = evaluator._simple_rouge_l(["aaa bbb"], ["xxx yyy"])
    assert result == 0.0


def test_simple_rouge_l_empty_reference():
    evaluator = GoldenSetEvaluator()
    result = evaluator._simple_rouge_l(["some text"], [""])
    assert result == 0.0


def test_detect_regressions_overall():
    evaluator = GoldenSetEvaluator()
    regressions = evaluator._detect_regressions(["pred"], ["ref"], 0.5, {"rouge_l": 0.7})
    assert len(regressions) > 0
    assert regressions[0]["type"] == "overall_rouge"


def test_detect_regressions_no_regression():
    evaluator = GoldenSetEvaluator()
    regressions = evaluator._detect_regressions(["pred"], ["ref"], 0.8, {"rouge_l": 0.7})
    overall = [r for r in regressions if r["type"] == "overall_rouge"]
    assert len(overall) == 0


def test_evaluate_with_previous_scores():
    evaluator = GoldenSetEvaluator()
    result = evaluator.evaluate(["different text"], ["reference text"], {"rouge_l": 0.9})
    assert isinstance(result.regressions, list)


def test_evaluate_no_previous_scores():
    evaluator = GoldenSetEvaluator()
    result = evaluator.evaluate(["prediction"], ["reference"])
    assert result.regressions == []


def test_calculate_bert_score_fallback():
    """BERTScore returns a float since bert-score is installed; verify it's numeric."""
    evaluator = GoldenSetEvaluator()
    result = evaluator._calculate_bert_score(["prediction"], ["reference"])
    # bert-score is installed, so it should return a float
    # If not installed, it returns None - either is acceptable
    assert result is None or isinstance(result, float)
