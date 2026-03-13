"""MLflow logger for tracking training and evaluation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from edge_llm_forge.config import TrackingConfig


class MLflowLogger:
    """MLflow logger context manager for tracking experiments."""

    def __init__(self, config: TrackingConfig):
        self.config = config
        self._run = None
        self._mlflow = None

    def __enter__(self) -> MLflowLogger:
        """Start MLflow run and return self."""
        # Lazy import to avoid requiring mlflow for all operations
        try:
            import mlflow
        except ImportError:
            raise ImportError(
                "mlflow is required for tracking. Install with: pip install mlflow"
            )

        self._mlflow = mlflow

        # Set tracking URI
        self._mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)

        # Set or create experiment
        experiment = self._mlflow.get_experiment_by_name(self.config.experiment_name)
        if experiment is None:
            experiment_id = self._mlflow.create_experiment(self.config.experiment_name)
        else:
            experiment_id = experiment.experiment_id

        self._mlflow.set_experiment(experiment_id=experiment_id)

        # Start run
        self._run = self._mlflow.start_run()
        return self

    def __exit__(self, *exc: Any) -> None:
        """End MLflow run."""
        if self._mlflow is not None and self._run is not None:
            self._mlflow.end_run()

    def log_params(self, params: dict[str, Any]) -> None:
        """Log parameters to MLflow.

        Args:
            params: Dictionary of parameters to log
        """
        if self._mlflow is None:
            raise RuntimeError("Logger not initialized. Use as context manager.")

        self._mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log metrics to MLflow.

        Args:
            metrics: Dictionary of metric name to value
            step: Optional step number for time series metrics
        """
        if self._mlflow is None:
            raise RuntimeError("Logger not initialized. Use as context manager.")

        self._mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path: Path) -> None:
        """Log an artifact (file) to MLflow.

        Args:
            path: Path to the artifact file
        """
        if self._mlflow is None:
            raise RuntimeError("Logger not initialized. Use as context manager.")

        if not path.exists():
            raise FileNotFoundError(f"Artifact not found: {path}")

        self._mlflow.log_artifact(str(path))

    def log_model(self, model_path: Path, metadata: dict[str, Any]) -> None:
        """Log a model directory and its metadata.

        Args:
            model_path: Path to the model directory
            metadata: Metadata dictionary to log as parameters
        """
        if self._mlflow is None:
            raise RuntimeError("Logger not initialized. Use as context manager.")

        if not model_path.exists():
            raise FileNotFoundError(f"Model path not found: {model_path}")

        # Log metadata as parameters
        self._mlflow.log_params({f"model_{k}": v for k, v in metadata.items()})

        # Log model directory as artifact
        self._mlflow.log_artifacts(str(model_path), artifact_path="model")
