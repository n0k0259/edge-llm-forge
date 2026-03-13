"""Model registry with quality gates."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from edge_llm_forge.config import TrackingConfig


@dataclass
class ModelMetadata:
    """Metadata for a model."""

    name: str
    version: str
    size_mb: float
    latency_ms: float | None = None
    safety_score: float | None = None
    param_count: int | None = None
    tags: dict[str, str] | None = None


@dataclass
class ModelInfo:
    """Information about a registered model."""

    name: str
    version: str
    path: str
    metadata: ModelMetadata
    registered_at: str
    passed_gates: bool


class ModelRegistry:
    """Registry for managing and validating models against quality gates."""

    def __init__(self, config: TrackingConfig):
        self.config = config
        self._models: dict[str, list[ModelInfo]] = {}  # name -> list of versions

    def check_quality_gates(self, metadata: ModelMetadata) -> tuple[bool, list[str]]:
        """Check if model metadata passes quality gate thresholds.

        Args:
            metadata: Model metadata to validate

        Returns:
            Tuple of (passed, list of failure reasons)
        """
        failures: list[str] = []
        gates = self.config.quality_gates

        # Check latency
        if "max_latency_ms" in gates and metadata.latency_ms is not None:
            if metadata.latency_ms > gates["max_latency_ms"]:
                failures.append(
                    f"Latency {metadata.latency_ms}ms exceeds "
                    f"max {gates['max_latency_ms']}ms"
                )

        # Check memory/size
        if "max_memory_mb" in gates:
            if metadata.size_mb > gates["max_memory_mb"]:
                failures.append(
                    f"Size {metadata.size_mb}MB exceeds max {gates['max_memory_mb']}MB"
                )

        # Check safety score
        if "min_safety_score" in gates and metadata.safety_score is not None:
            if metadata.safety_score < gates["min_safety_score"]:
                failures.append(
                    f"Safety score {metadata.safety_score} below "
                    f"minimum {gates['min_safety_score']}"
                )

        # Check golden set ROUGE score (if present in metadata.tags)
        if "min_golden_set_rouge" in gates and metadata.tags is not None:
            rouge_score = metadata.tags.get("golden_set_rouge")
            if rouge_score is not None:
                try:
                    rouge_val = float(rouge_score)
                    if rouge_val < gates["min_golden_set_rouge"]:
                        failures.append(
                            f"Golden set ROUGE {rouge_val} below "
                            f"minimum {gates['min_golden_set_rouge']}"
                        )
                except ValueError:
                    pass

        passed = len(failures) == 0
        return passed, failures

    def register(self, model_path: Path, metadata: ModelMetadata) -> ModelInfo:
        """Register a model with the registry.

        Args:
            model_path: Path to the model directory
            metadata: Model metadata

        Returns:
            ModelInfo object with registration details

        Raises:
            FileNotFoundError: If model_path doesn't exist
            ValueError: If model fails quality gates
        """
        if not model_path.exists():
            raise FileNotFoundError(f"Model path not found: {model_path}")

        # Check quality gates
        passed, failures = self.check_quality_gates(metadata)

        if not passed:
            failure_msg = "; ".join(failures)
            raise ValueError(f"Model failed quality gates: {failure_msg}")

        # Create ModelInfo
        model_info = ModelInfo(
            name=metadata.name,
            version=metadata.version,
            path=str(model_path.absolute()),
            metadata=metadata,
            registered_at=datetime.utcnow().isoformat(),
            passed_gates=passed,
        )

        # Store in registry
        if metadata.name not in self._models:
            self._models[metadata.name] = []

        self._models[metadata.name].append(model_info)

        return model_info

    def get_model(self, name: str, version: str | None = None) -> ModelInfo | None:
        """Get a model from the registry.

        Args:
            name: Model name
            version: Model version (if None, returns latest)

        Returns:
            ModelInfo if found, None otherwise
        """
        if name not in self._models:
            return None

        versions = self._models[name]
        if not versions:
            return None

        if version is None:
            # Return latest (last registered)
            return versions[-1]

        # Find specific version
        for model_info in versions:
            if model_info.version == version:
                return model_info

        return None

    def list_models(self) -> list[ModelInfo]:
        """List all registered models.

        Returns:
            List of all ModelInfo objects
        """
        all_models: list[ModelInfo] = []
        for versions in self._models.values():
            all_models.extend(versions)
        return all_models
