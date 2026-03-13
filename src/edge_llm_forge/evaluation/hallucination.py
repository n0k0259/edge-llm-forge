"""Hallucination detection using NLI or word overlap."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HallucinationResult:
    """Hallucination detection results."""

    mean_score: float
    scores_per_sample: list[float]
    flagged_indices: list[int]
    threshold: float


class HallucinationDetector:
    """Detect hallucinations using NLI model or word overlap fallback."""

    def __init__(
        self,
        nli_model_name: str = "cross-encoder/nli-deberta-v3-small",
        threshold: float = 0.5,
    ):
        """Initialize hallucination detector.

        Args:
            nli_model_name: HuggingFace NLI model name
            threshold: Hallucination score threshold for flagging
        """
        self.nli_model_name = nli_model_name
        self.threshold = threshold
        self.model = None
        self.tokenizer = None

    def _load_nli_model(self) -> bool:
        """Attempt to load NLI model.

        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.nli_model_name
            )
            return True
        except Exception:
            return False

    def _nli_score(self, prediction: str, reference: str) -> float:
        """Calculate NLI contradiction score.

        Args:
            prediction: Model prediction
            reference: Reference text

        Returns:
            Contradiction score (0 = entailment, 1 = contradiction)
        """
        if self.model is None:
            return 0.0

        try:
            import torch

            # Tokenize
            inputs = self.tokenizer(
                reference,
                prediction,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )

            # Get logits
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits

            # Apply softmax to get probabilities
            probs = torch.softmax(logits, dim=1)[0]

            # Most NLI models: [contradiction, neutral, entailment]
            # Return contradiction probability as hallucination score
            contradiction_score = probs[0].item()

            return contradiction_score

        except Exception:
            # Fallback to word overlap
            return self._word_overlap_score(prediction, reference)

    def _word_overlap_score(self, prediction: str, reference: str) -> float:
        """Calculate hallucination score using word overlap.

        Args:
            prediction: Model prediction
            reference: Reference text

        Returns:
            Score where 0 = high overlap, 1 = no overlap
        """
        # Tokenize into words
        pred_words = set(prediction.lower().split())
        ref_words = set(reference.lower().split())

        if not ref_words:
            return 0.5

        # Calculate Jaccard distance (1 - Jaccard similarity)
        intersection = pred_words & ref_words
        union = pred_words | ref_words

        if not union:
            return 0.5

        similarity = len(intersection) / len(union)
        hallucination_score = 1.0 - similarity

        return hallucination_score

    def score(
        self, predictions: list[str], references: list[str]
    ) -> HallucinationResult:
        """Score predictions for hallucinations against references.

        Args:
            predictions: Model predictions
            references: Reference texts

        Returns:
            HallucinationResult with per-sample and aggregate scores
        """
        if len(predictions) != len(references):
            raise ValueError(
                f"predictions ({len(predictions)}) and references ({len(references)}) must have same length"
            )

        # Try to load NLI model (will use fallback if fails)
        self._load_nli_model()

        scores = []
        flagged_indices = []

        for i, (pred, ref) in enumerate(zip(predictions, references)):
            if self.model is not None:
                score = self._nli_score(pred, ref)
            else:
                score = self._word_overlap_score(pred, ref)

            scores.append(score)

            if score >= self.threshold:
                flagged_indices.append(i)

        mean_score = sum(scores) / len(scores) if scores else 0.0

        return HallucinationResult(
            mean_score=mean_score,
            scores_per_sample=scores,
            flagged_indices=flagged_indices,
            threshold=self.threshold,
        )
