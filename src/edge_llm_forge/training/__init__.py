"""Fine-tuning engine: PyTorch trainer, LoRA/QLoRA, quantization."""

from edge_llm_forge.training.peft_config import get_lora_config, get_target_modules
from edge_llm_forge.training.quantization import ModelSize, export_gguf, export_onnx, get_model_size
from edge_llm_forge.training.reproducibility import (
    get_training_fingerprint,
    hash_config,
    hash_dataset,
    set_seed,
)
from edge_llm_forge.training.trainer import ForgeTrainer, TrainResult

__all__ = [
    "ForgeTrainer",
    "TrainResult",
    "get_lora_config",
    "get_target_modules",
    "export_onnx",
    "export_gguf",
    "get_model_size",
    "ModelSize",
    "set_seed",
    "hash_config",
    "hash_dataset",
    "get_training_fingerprint",
]
