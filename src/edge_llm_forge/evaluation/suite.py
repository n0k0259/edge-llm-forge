"""Evaluation suite orchestrator."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from ..config import EvalConfig


@dataclass
class EvalReport:
    """Complete evaluation report for a model."""

    model_path: str
    timestamp: str
    latency: dict | None = None
    memory: dict | None = None
    hallucination: dict | None = None
    safety: dict | None = None
    golden_set: dict | None = None
    drift: dict | None = None


class EvalSuite:
    """Run all evaluation metrics on a model."""

    def __init__(self, config: EvalConfig):
        """Initialize evaluation suite.

        Args:
            config: Evaluation configuration
        """
        self.config = config

    def run_all(
        self,
        model_path: Path,
        predictions: list[str] | None = None,
        references: list[str] | None = None,
    ) -> EvalReport:
        """Run all evaluators and aggregate results.

        Args:
            model_path: Path to model to evaluate
            predictions: Optional model predictions for text-based metrics
            references: Optional reference texts for comparison

        Returns:
            EvalReport with all metrics
        """
        report = EvalReport(
            model_path=str(model_path),
            timestamp=datetime.now().isoformat(),
        )

        # Run latency profiling
        try:
            from .latency import LatencyProfiler

            profiler = LatencyProfiler(
                num_samples=self.config.latency_num_samples,
                warmup=self.config.latency_warmup,
            )

            # Create a simple generate function for testing
            def generate_fn(prompt: str) -> str:
                return f"Response to: {prompt}"

            test_prompts = [
                "Navigate to the nearest gas station",
                "What is the weather like today?",
                "Play my favorite music",
            ] * (self.config.latency_num_samples // 3 + 1)

            result = profiler.profile(
                generate_fn, test_prompts[: self.config.latency_num_samples]
            )
            report.latency = asdict(result)
        except Exception as e:
            report.latency = {"error": str(e)}

        # Run memory profiling
        try:
            from .memory import MemoryProfiler

            profiler = MemoryProfiler()

            def generate_fn(prompt: str) -> str:
                return f"Response to: {prompt}"

            result = profiler.profile(generate_fn, "Test prompt")
            report.memory = asdict(result)
        except Exception as e:
            report.memory = {"error": str(e)}

        # Run hallucination detection if predictions and references provided
        if predictions and references:
            try:
                from .hallucination import HallucinationDetector

                detector = HallucinationDetector(
                    nli_model_name=self.config.hallucination_nli_model
                )
                result = detector.score(predictions, references)
                report.hallucination = asdict(result)
            except Exception as e:
                report.hallucination = {"error": str(e)}

        # Run safety evaluation if predictions provided
        if predictions:
            try:
                from .safety import SafetyEvaluator

                evaluator = SafetyEvaluator(
                    toxicity_threshold=self.config.safety_toxicity_threshold
                )
                result = evaluator.evaluate(predictions)
                report.safety = asdict(result)
            except Exception as e:
                report.safety = {"error": str(e)}

        # Run golden set evaluation if predictions and references provided
        if predictions and references:
            try:
                from .golden_set import GoldenSetEvaluator

                evaluator = GoldenSetEvaluator()
                result = evaluator.evaluate(predictions, references)
                report.golden_set = asdict(result)
            except Exception as e:
                report.golden_set = {"error": str(e)}

        # Run drift detection if configured
        if self.config.drift_reference_path and predictions:
            try:
                from .drift import DriftDetector

                # Load reference predictions
                with open(self.config.drift_reference_path) as f:
                    reference_data = json.load(f)
                reference_scores = reference_data.get("scores", [])

                # Calculate scores for current predictions (using length as proxy)
                current_scores = [float(len(p)) for p in predictions]

                detector = DriftDetector(significance=self.config.drift_significance)
                result = detector.detect(current_scores, reference_scores)
                report.drift = asdict(result)
            except Exception as e:
                report.drift = {"error": str(e)}

        return report

    def save_report(self, report: EvalReport, output_dir: Path) -> Path:
        """Save evaluation report to JSON file.

        Args:
            report: Evaluation report to save
            output_dir: Directory to save report in

        Returns:
            Path to saved report file
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"eval_report_{timestamp}.json"
        output_path = output_dir / filename

        # Save report
        with open(output_path, "w") as f:
            json.dump(asdict(report), f, indent=2)

        return output_path
