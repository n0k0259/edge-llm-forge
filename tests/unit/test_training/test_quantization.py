"""Unit tests for quantization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from edge_llm_forge.training.quantization import ModelSize, export_gguf, export_onnx, get_model_size


def test_model_size_dataclass():
    size = ModelSize(size_mb=100.5, param_count=1_000_000)
    assert size.size_mb == 100.5
    assert size.param_count == 1_000_000


def test_model_size_no_params():
    size = ModelSize(size_mb=100.5, param_count=None)
    assert size.param_count is None


def test_get_model_size(tmp_output):
    model_dir = tmp_output / "test_model"
    model_dir.mkdir()
    (model_dir / "pytorch_model.bin").write_bytes(b"0" * 1024 * 1024 * 100)
    (model_dir / "model.safetensors").write_bytes(b"0" * 1024 * 1024 * 50)
    config = {"hidden_size": 512, "num_hidden_layers": 12}
    (model_dir / "config.json").write_text(json.dumps(config))

    size = get_model_size(model_dir)
    assert size.size_mb == pytest.approx(150.0, rel=0.01)
    assert size.param_count is not None
    assert size.param_count > 0


def test_get_model_size_no_config(tmp_output):
    model_dir = tmp_output / "test_model"
    model_dir.mkdir()
    (model_dir / "pytorch_model.bin").write_bytes(b"0" * 1024 * 1024 * 50)

    size = get_model_size(model_dir)
    assert size.size_mb == pytest.approx(50.0, rel=0.01)
    assert size.param_count is None


def test_get_model_size_not_found():
    with pytest.raises(FileNotFoundError):
        get_model_size(Path("/nonexistent/path"))


def test_get_model_size_empty_dir(tmp_output):
    model_dir = tmp_output / "empty_model"
    model_dir.mkdir()
    size = get_model_size(model_dir)
    assert size.size_mb == 0.0
    assert size.param_count is None


def test_export_onnx(tmp_output):
    """Test ONNX export with mocked torch and transformers."""
    model_path = tmp_output / "model"
    model_path.mkdir()
    output_path = tmp_output / "model.onnx"

    mock_torch = MagicMock()
    mock_model_cls = MagicMock()
    mock_tokenizer_cls = MagicMock()
    mock_tokenizer_instance = MagicMock()
    mock_tokenizer_instance.return_value = {"input_ids": MagicMock(), "attention_mask": MagicMock()}
    mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer_instance
    mock_model_cls.from_pretrained.return_value = MagicMock()

    mock_transformers = MagicMock()
    mock_transformers.AutoModelForCausalLM = mock_model_cls
    mock_transformers.AutoTokenizer = mock_tokenizer_cls

    with patch.dict("sys.modules", {"torch": mock_torch, "transformers": mock_transformers}):
        result = export_onnx(model_path, output_path)

    assert result == output_path


def test_export_onnx_no_torch(tmp_output):
    """Test ONNX export raises error without torch."""
    model_path = tmp_output / "model"
    model_path.mkdir()
    output_path = tmp_output / "model.onnx"

    with patch.dict("sys.modules", {"torch": None}):
        with pytest.raises((ImportError, NotImplementedError)):
            export_onnx(model_path, output_path)


def test_export_gguf_not_implemented(tmp_output):
    with pytest.raises(NotImplementedError, match="llama.cpp"):
        export_gguf(tmp_output / "model", tmp_output / "model.gguf")


def test_export_gguf_custom_quant_type(tmp_output):
    with pytest.raises(NotImplementedError, match="llama.cpp"):
        export_gguf(tmp_output / "model", tmp_output / "model.gguf", quant_type="q8_0")
