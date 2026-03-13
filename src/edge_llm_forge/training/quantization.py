"""Model quantization and export utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelSize:
    """Model size information."""

    size_mb: float
    param_count: int | None


def export_onnx(model_path: Path, output_path: Path, opset: int = 17) -> Path:
    """Export model to ONNX format.

    Args:
        model_path: Path to PyTorch model
        output_path: Where to save ONNX model
        opset: ONNX opset version

    Returns:
        Path to exported ONNX model
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path), trust_remote_code=True
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), trust_remote_code=True
        )

        # Create dummy input
        dummy_text = "Hello, world!"
        inputs = tokenizer(dummy_text, return_tensors="pt")

        # Export to ONNX
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            model,
            (inputs["input_ids"],),
            str(output_path),
            opset_version=opset,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size", 1: "sequence_length"},
            },
        )

        return output_path

    except ImportError as e:
        raise NotImplementedError(
            f"ONNX export requires torch and transformers: {e}"
        ) from e


def export_gguf(model_path: Path, output_path: Path, quant_type: str = "q4_0") -> Path:
    """Export model to GGUF format (llama.cpp).

    Args:
        model_path: Path to PyTorch model
        output_path: Where to save GGUF model
        quant_type: Quantization type (q4_0, q4_1, q5_0, q5_1, q8_0)

    Returns:
        Path to exported GGUF model

    Raises:
        NotImplementedError: GGUF export requires llama.cpp integration
    """
    raise NotImplementedError(
        "GGUF export requires llama.cpp. "
        "Install llama.cpp and use convert.py from the llama.cpp repository: "
        "https://github.com/ggerganov/llama.cpp\n"
        f"Example: python convert.py {model_path} --outfile {output_path} --outtype {quant_type}"
    )


def get_model_size(path: Path) -> ModelSize:
    """Calculate model size from saved files.

    Args:
        path: Path to model directory

    Returns:
        ModelSize with file size and parameter count
    """
    if not path.exists():
        raise FileNotFoundError(f"Model path not found: {path}")

    # Calculate total size of model files
    total_bytes = 0
    model_extensions = [".bin", ".safetensors", ".pt", ".pth"]

    for ext in model_extensions:
        for file_path in path.glob(f"*{ext}"):
            total_bytes += file_path.stat().st_size

    size_mb = total_bytes / (1024 * 1024)

    # Try to read parameter count from config
    param_count = None
    config_path = path / "config.json"

    if config_path.exists():
        import json

        try:
            with open(config_path) as f:
                config = json.load(f)

            # Different models store this differently
            if "num_parameters" in config:
                param_count = config["num_parameters"]
            elif "n_params" in config:
                param_count = config["n_params"]
            # Calculate from hidden_size * num_layers if available
            elif all(k in config for k in ["hidden_size", "num_hidden_layers"]):
                # Rough approximation: hidden_size^2 * num_layers * 4
                hidden_size = config["hidden_size"]
                num_layers = config["num_hidden_layers"]
                param_count = hidden_size * hidden_size * num_layers * 4

        except (json.JSONDecodeError, KeyError):
            pass

    return ModelSize(size_mb=size_mb, param_count=param_count)
