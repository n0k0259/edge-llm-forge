"""PEFT/LoRA configuration utilities."""

from __future__ import annotations

from ..config import LoRAConfig

# Target modules for different model architectures
TARGET_MODULES = {
    "Qwen/Qwen2-0.5B": ["q_proj", "v_proj"],
    "microsoft/Phi-3-mini-4k-instruct": ["qkv_proj", "o_proj"],
    "google/gemma-2b": ["q_proj", "v_proj"],
}


def get_lora_config(config: LoRAConfig) -> dict:
    """Convert LoRAConfig to dict for PEFT library.

    Args:
        config: LoRA configuration object

    Returns:
        Dictionary compatible with PEFT LoraConfig
    """
    return {
        "r": config.r,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "target_modules": config.target_modules,
        "task_type": config.task_type,
    }


def get_target_modules(model_name: str) -> list[str]:
    """Get target modules for LoRA based on model architecture.

    Args:
        model_name: HuggingFace model name

    Returns:
        List of module names to apply LoRA to
    """
    # Try exact match first
    if model_name in TARGET_MODULES:
        return TARGET_MODULES[model_name]

    # Try partial match (e.g., "Qwen2" in model name)
    for key, modules in TARGET_MODULES.items():
        if key.split("/")[-1].lower() in model_name.lower():
            return modules

    # Default fallback
    return ["q_proj", "v_proj"]
