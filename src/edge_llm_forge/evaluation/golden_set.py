"""Golden set evaluation with ROUGE and exact match."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GoldenSetResult:
    """Golden set evaluation results."""

    rouge_l: float
    exact_match_rate: float
    bert_score_f1: float | None
    num_samples: int
    regressions: list[dict]


class GoldenSetEvaluator:
    """Evaluate predictions against golden reference set."""

    def evaluate(
        self,
        predictions: list[str],
        references: list[str],
        previous_scores: dict | None = None,
    ) -> GoldenSetResult:
        """Evaluate predictions against references.

        Args:
            predictions: Model predictions
            references: Reference texts
            previous_scores: Optional previous scores to detect regressions

        Returns:
            GoldenSetResult with metrics
        """
        if len(predictions) != len(references):
            raise ValueError(
                f"predictions ({len(predictions)}) and references ({len(references)}) must have same length"
            )

        # Calculate ROUGE-L
        rouge_l = self._calculate_rouge_l(predictions, references)

        # Calculate exact match
        exact_matches = sum(
            1 for pred, ref in zip(predictions, references) if pred.strip() == ref.strip()
        )
        exact_match_rate = exact_matches / len(predictions) if predictions else 0.0

        # Try to calculate BERTScore
        bert_score_f1 = self._calculate_bert_score(predictions, references)

        # Detect regressions
        regressions = []
        if previous_scores:
            regressions = self._detect_regressions(
                predictions, references, rouge_l, previous_scores
            )

        return GoldenSetResult(
            rouge_l=rouge_l,
            exact_match_rate=exact_match_rate,
            bert_score_f1=bert_score_f1,
            num_samples=len(predictions),
            regressions=regressions,
        )

    def _calculate_rouge_l(
        self, predictions: list[str], references: list[str]
    ) -> float:
        """Calculate ROUGE-L score.

        Args:
            predictions: Model predictions
            references: Reference texts

        Returns:
            Mean ROUGE-L F1 score
        """
        try:
            from rouge_score import rouge_scorer

            scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

            scores = []
            for pred, ref in zip(predictions, references):
                score = scorer.score(ref, pred)
                scores.append(score["rougeL"].fmeasure)

            return sum(scores) / len(scores) if scores else 0.0

        except ImportError:
            # Fallback: simple LCS-based ROUGE-L approximation
            return self._simple_rouge_l(predictions, references)

    def _simple_rouge_l(
        self, predictions: list[str], references: list[str]
    ) -> float:
        """Simple ROUGE-L approximation using word overlap.

        Args:
            predictions: Model predictions
            references: Reference texts

        Returns:
            Approximate ROUGE-L score
        """
        scores = []

        for pred, ref in zip(predictions, references):
            pred_words = pred.split()
            ref_words = ref.split()

            # Calculate word overlap as proxy for LCS
            pred_set = set(pred_words)
            ref_set = set(ref_words)

            if not ref_set:
                scores.append(0.0)
                continue

            overlap = len(pred_set & ref_set)
            precision = overlap / len(pred_set) if pred_set else 0.0
            recall = overlap / len(ref_set) if ref_set else 0.0

            if precision + recall == 0:
                f1 = 0.0
            else:
                f1 = 2 * (precision * recall) / (precision + recall)

            scores.append(f1)

        return sum(scores) / len(scores) if scores else 0.0

    def _calculate_bert_score(
        self, predictions: list[str], references: list[str]
    ) -> float | None:
        """Calculate BERTScore F1.

        Args:
            predictions: Model predictions
            references: Reference texts

        Returns:
            Mean BERTScore F1 or None if unavailable
        """
        if not predictions or not references:
            return None

        try:
            from bert_score import score

            P, R, F1 = score(
                predictions, references, lang="en", verbose=False, device="cpu"
            )
            return float(F1.mean())

        except ImportError:
            return None

    def _detect_regressions(
        self,
        predictions: list[str],
        references: list[str],
        current_rouge: float,
        previous_scores: dict,
    ) -> list[dict]:
        """Detect regressions compared to previous scores.

        Args:
            predictions: Current predictions
            references: Reference texts
            current_rouge: Current ROUGE-L score
            previous_scores: Previous evaluation scores

        Returns:
            List of samples that regressed
        """
        regressions = []

        # Check if overall ROUGE-L decreased
        if "rouge_l" in previous_scores:
            previous_rouge = previous_scores["rouge_l"]
            if current_rouge < previous_rouge - 0.05:  # 5% threshold
                regressions.append(
                    {
                        "type": "overall_rouge",
                        "previous": previous_rouge,
                        "current": current_rouge,
                        "delta": current_rouge - previous_rouge,
                    }
                )

        # Check per-sample regressions if available
        if "per_sample_scores" in previous_scores:
            try:
                from rouge_score import rouge_scorer

                scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

                for i, (pred, ref) in enumerate(zip(predictions, references)):
                    current_score = scorer.score(ref, pred)["rougeL"].fmeasure

                    if i < len(previous_scores["per_sample_scores"]):
                        previous_score = previous_scores["per_sample_scores"][i]

                        if current_score < previous_score - 0.1:  # 10% threshold
                            regressions.append(
                                {
                                    "type": "sample",
                                    "index": i,
                                    "previous": previous_score,
                                    "current": current_score,
                                    "prediction": pred[:100],
                                }
                            )
            except ImportError:
                pass

        return regressions
