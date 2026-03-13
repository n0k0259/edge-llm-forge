"""Central configuration system using Pydantic v2 + YAML."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class PrivacyStrategy(str, Enum):
    HASH = "hash"
    REPLACE = "replace"
    REDACT = "redact"


class InstructionFormat(str, Enum):
    ALPACA = "alpaca"
    CHATML = "chatml"
    VICUNA = "vicuna"


class QuantFormat(str, Enum):
    ONNX = "onnx"
    GGUF = "gguf"
    NONE = "none"


# --- Privacy Config ---


class PIIEntityConfig(BaseModel):
    entity_type: str
    strategy: PrivacyStrategy = PrivacyStrategy.REPLACE
    score_threshold: float = 0.7


class PrivacyConfig(BaseModel):
    entities: list[PIIEntityConfig] = Field(default_factory=lambda: [
        PIIEntityConfig(entity_type="PERSON"),
        PIIEntityConfig(entity_type="EMAIL_ADDRESS"),
        PIIEntityConfig(entity_type="PHONE_NUMBER"),
        PIIEntityConfig(entity_type="LOCATION", strategy=PrivacyStrategy.HASH),
    ])
    hmac_secret: str = "edge-llm-forge-default-key"
    locale: str = "en_US"
    audit_log_path: Path = Path("logs/privacy_audit.jsonl")


# --- Dataset Factory Config ---


class SyntheticDomain(str, Enum):
    NAVIGATION = "navigation"
    CLIMATE = "climate"
    MEDIA = "media"
    VEHICLE_STATUS = "vehicle_status"


class DatasetConfig(BaseModel):
    instruction_format: InstructionFormat = InstructionFormat.CHATML
    domains: list[SyntheticDomain] = Field(
        default_factory=lambda: list(SyntheticDomain)
    )
    samples_per_domain: int = 200
    preference_pairs_per_sample: int = 2
    toxicity_threshold: float = 0.3
    dedup_threshold: float = 0.85
    mixing_weights: dict[str, float] = Field(
        default_factory=lambda: {"instruction": 0.5, "preference": 0.3, "synthetic": 0.2}
    )
    output_dir: Path = Path("data/processed")


# --- Training Config ---


class LoRAConfig(BaseModel):
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])
    task_type: str = "CAUSAL_LM"


class TrainingConfig(BaseModel):
    model_name: str = "Qwen/Qwen2-0.5B"
    output_dir: Path = Path("output/models")
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.1
    max_seq_length: int = 512
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    quantization: QuantFormat = QuantFormat.NONE
    seed: int = 42
    fp16: bool = False
    bf16: bool = False
    use_cpu: bool = True


# --- Evaluation Config ---


class EvalConfig(BaseModel):
    model_path: Path = Path("output/models/qwen2_05b")
    golden_set_path: Path = Path("data/golden_set.jsonl")
    latency_num_samples: int = 50
    latency_warmup: int = 5
    memory_track_peak: bool = True
    hallucination_nli_model: str = "cross-encoder/nli-deberta-v3-small"
    safety_toxicity_threshold: float = 0.3
    drift_reference_path: Path | None = None
    drift_significance: float = 0.05
    output_dir: Path = Path("output/eval_reports")


# --- Tracking Config ---


class TrackingConfig(BaseModel):
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "edge-llm-forge"
    registry_name: str = "edge-models"
    quality_gates: dict[str, float] = Field(
        default_factory=lambda: {
            "max_latency_ms": 500.0,
            "max_memory_mb": 1024.0,
            "min_safety_score": 0.8,
            "min_golden_set_rouge": 0.3,
        }
    )


# --- Top-Level Config ---


class ForgeConfig(BaseSettings):
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvalConfig = Field(default_factory=EvalConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)

    model_config = {"env_prefix": "FORGE_", "env_nested_delimiter": "__"}


def load_config(config_path: Path | str | None = None, **overrides: Any) -> ForgeConfig:
    """Load configuration from YAML file with optional overrides."""
    if config_path is None:
        return ForgeConfig(**overrides)

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    raw.update(overrides)
    return ForgeConfig(**raw)
