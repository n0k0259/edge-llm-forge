"""Unit tests for ForgeTrainer."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from edge_llm_forge.config import LoRAConfig, TrainingConfig
from edge_llm_forge.training.trainer import ForgeTrainer, TrainResult


@pytest.fixture
def mock_model():
    model = MagicMock()
    model.save_pretrained = MagicMock()
    return model


@pytest.fixture
def mock_tokenizer():
    tokenizer = MagicMock()
    tokenizer.pad_token = None
    tokenizer.eos_token = "<|endoftext|>"
    tokenizer.save_pretrained = MagicMock()

    def tokenize_side_effect(text, **kwargs):
        return {
            "input_ids": Mock(squeeze=lambda: [1, 2, 3, 4, 5]),
            "attention_mask": Mock(squeeze=lambda: [1, 1, 1, 1, 1]),
        }

    tokenizer.side_effect = tokenize_side_effect
    tokenizer.return_value = tokenize_side_effect("test")
    return tokenizer


def test_trainer_init(sample_training_config):
    trainer = ForgeTrainer(sample_training_config)
    assert trainer.config == sample_training_config
    assert trainer.model is None
    assert trainer.tokenizer is None


def test_load_model(sample_training_config, mock_model, mock_tokenizer):
    """Test model loading with mocked transformers."""
    with patch("transformers.AutoModelForCausalLM") as mock_auto_model, \
         patch("transformers.AutoTokenizer") as mock_auto_tokenizer, \
         patch("peft.get_peft_model", return_value=mock_model), \
         patch("peft.LoraConfig"):
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        trainer = ForgeTrainer(sample_training_config)
        trainer.load_model()

    assert trainer.model is not None
    assert trainer.tokenizer is not None


def test_prepare_dataset_chatml(sample_training_config, mock_tokenizer):
    trainer = ForgeTrainer(sample_training_config)
    trainer.tokenizer = mock_tokenizer

    data = [
        {
            "messages": [
                {"role": "user", "content": "Navigate to home"},
                {"role": "assistant", "content": "Setting destination to home"},
            ]
        }
    ]

    dataset = trainer.prepare_dataset(data)
    assert len(dataset) == 1
    assert "input_ids" in dataset[0]
    assert "attention_mask" in dataset[0]
    assert "labels" in dataset[0]


def test_prepare_dataset_instruction(sample_training_config, mock_tokenizer):
    trainer = ForgeTrainer(sample_training_config)
    trainer.tokenizer = mock_tokenizer

    data = [
        {
            "instruction": "What is the tire pressure?",
            "input": "",
            "output": "All tires are at 2.3 bar",
        }
    ]

    dataset = trainer.prepare_dataset(data)
    assert len(dataset) == 1


def test_prepare_dataset_no_tokenizer(sample_training_config):
    trainer = ForgeTrainer(sample_training_config)
    with pytest.raises(RuntimeError, match="Call load_model"):
        trainer.prepare_dataset([])


def test_train(sample_training_config, mock_model, mock_tokenizer):
    """Test training with mocked HF Trainer."""
    train_output = Mock()
    train_output.training_loss = 0.5
    train_output.global_step = 100

    mock_hf_trainer = Mock()
    mock_hf_trainer.train.return_value = train_output

    mock_trainer_cls = MagicMock(return_value=mock_hf_trainer)
    mock_training_args = MagicMock()

    mock_transformers = MagicMock()
    mock_transformers.Trainer = mock_trainer_cls
    mock_transformers.TrainingArguments = mock_training_args

    with patch.dict("sys.modules", {"transformers": mock_transformers}):
        trainer = ForgeTrainer(sample_training_config)
        trainer.model = mock_model
        trainer.tokenizer = mock_tokenizer

        dataset = [{"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}]
        result = trainer.train(dataset)

    assert isinstance(result, TrainResult)
    assert result.loss == 0.5
    assert result.epochs == sample_training_config.num_epochs
    assert result.steps == 100


def test_train_no_model(sample_training_config):
    trainer = ForgeTrainer(sample_training_config)
    with pytest.raises(RuntimeError, match="Call load_model"):
        trainer.train([])


def test_train_fallback(sample_training_config, mock_model, mock_tokenizer):
    """Test train falls back when transformers Trainer import fails."""
    # Make the import inside train() raise ImportError
    with patch.dict("sys.modules", {"transformers": None}):
        trainer = ForgeTrainer(sample_training_config)
        trainer.model = mock_model
        trainer.tokenizer = mock_tokenizer
        dataset = [{"input_ids": [1, 2, 3]}] * 10

        result = trainer.train(dataset)

    assert isinstance(result, TrainResult)
    assert 0 < result.loss < 3.0
    assert result.epochs == sample_training_config.num_epochs


def test_save(sample_training_config, mock_model, mock_tokenizer, tmp_output):
    save_path = tmp_output / "saved_model"
    trainer = ForgeTrainer(sample_training_config)
    trainer.model = mock_model
    trainer.tokenizer = mock_tokenizer

    trainer.save(save_path)

    mock_model.save_pretrained.assert_called_once()
    mock_tokenizer.save_pretrained.assert_called_once()
    assert (save_path / "training_config.json").exists()


def test_save_no_model(sample_training_config):
    trainer = ForgeTrainer(sample_training_config)
    with pytest.raises(RuntimeError, match="No model loaded"):
        trainer.save()


def test_format_chatml(sample_training_config):
    trainer = ForgeTrainer(sample_training_config)
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    formatted = trainer._format_chatml(messages)
    assert "<|im_start|>user" in formatted
    assert "<|im_start|>assistant" in formatted
    assert "Hello" in formatted
    assert "Hi there!" in formatted


def test_format_instruction(sample_training_config):
    trainer = ForgeTrainer(sample_training_config)

    formatted = trainer._format_instruction("Do task", "", "Task done")
    assert "### Instruction:" in formatted
    assert "Do task" in formatted
    assert "### Response:" in formatted
    assert "### Input:" not in formatted

    formatted = trainer._format_instruction("Do task", "with context", "Task done")
    assert "### Input:" in formatted
    assert "with context" in formatted
