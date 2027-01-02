"""학습 스크립트가 시작되고 LoRA·평가 지표가 연결되는지 확인한다. 가중치를 내려받거나 학습하지 않는다."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from transformers import (
    MT5Config,
    MT5ForConditionalGeneration,
    Seq2SeqTrainer,
    T5Config,
    T5ForConditionalGeneration,
)

from paintune.utils import config, train

ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"

    def __call__(self, texts, max_length, **kwargs):
        return {
            "input_ids": [[2] * (max_length - 1) + [self.pad_token_id] for _ in texts],
            "attention_mask": [[1] * (max_length - 1) + [0] for _ in texts],
        }

    def decode(self, token_ids, skip_special_tokens=True):
        return "답: 5/16"

    def batch_decode(self, sequences, skip_special_tokens=True):
        return ["답: 5/16" for _ in sequences]


def test_training_args_precision_and_defaults(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cpu_args = train.build_training_args(output_dir=str(tmp_path), model_checkpoint="google/mt5-base")

    assert cpu_args.fp16 is False
    assert cpu_args.bf16 is False
    assert cpu_args.eval_strategy == cpu_args.save_strategy == "epoch"
    assert cpu_args.learning_rate == config.LEARNING_RATE
    assert cpu_args.weight_decay == config.WEIGHT_DECAY
    assert cpu_args.predict_with_generate is True
    assert cpu_args.generation_max_length == config.MAX_TARGET_LENGTH

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    mt5_no_bf16 = train.build_training_args(
        output_dir=str(tmp_path), model_checkpoint="google/mt5-base"
    )
    assert mt5_no_bf16.fp16 is False
    assert mt5_no_bf16.bf16 is False

    # transformers가 실제 CUDA 없이 bf16/fp16 검증을 수행할 수 있으므로 인자 전달을 직접 확인한다.
    captured_kwargs = []
    original_cls = train.Seq2SeqTrainingArguments

    def spy_args(**kwargs):
        captured_kwargs.append(kwargs)
        return kwargs

    monkeypatch.setattr(train, "Seq2SeqTrainingArguments", spy_args)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    train.build_training_args(output_dir=str(tmp_path), model_checkpoint="google/mt5-base")
    assert captured_kwargs[-1]["fp16"] is False
    assert captured_kwargs[-1]["bf16"] is True

    train.build_training_args(output_dir=str(tmp_path), model_checkpoint="google/flan-t5-base")
    assert captured_kwargs[-1]["fp16"] is True
    assert captured_kwargs[-1]["bf16"] is False
    monkeypatch.setattr(train, "Seq2SeqTrainingArguments", original_cls)


@pytest.mark.parametrize("model_kind", ["t5", "mt5"])
def test_main_wires_up_to_evaluation(monkeypatch, tmp_path, capsys, model_kind):
    """작은 무작위 T5/mT5로 main()을 돌린다. train()은 순전파·생성 평가만 하는 evaluate()로 바꾼다."""
    if model_kind == "mt5":
        tiny = MT5ForConditionalGeneration(
            MT5Config(
                vocab_size=32,
                d_model=8,
                d_kv=4,
                d_ff=16,
                num_layers=1,
                num_heads=2,
                decoder_start_token_id=0,
                pad_token_id=0,
                eos_token_id=1,
            )
        )
    else:
        tiny = T5ForConditionalGeneration(
            T5Config(
                vocab_size=32,
                d_model=8,
                d_kv=4,
                d_ff=16,
                num_layers=1,
                num_heads=2,
                decoder_start_token_id=0,
                pad_token_id=0,
                eos_token_id=1,
            )
        )
    metrics = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "load_tokenizer", lambda _: FakeTokenizer())
    monkeypatch.setattr(train.AutoModelForSeq2SeqLM, "from_pretrained", lambda _: tiny)
    monkeypatch.setattr(Seq2SeqTrainer, "train", lambda self: metrics.update(self.evaluate()))
    monkeypatch.setattr(Seq2SeqTrainer, "save_model", lambda self, *a: None)

    train.main()

    captured = capsys.readouterr()
    assert "eval_loss" in metrics
    assert "eval_math_accuracy" in metrics
    assert "trainable params:" in captured.out
    assert "학습 가능한 파라미터: None" not in captured.out


def test_bad_data_path_exits_nonzero(tmp_path):
    code = (
        "import sys; from paintune.utils import train; "
        "train.DATA_PATH = sys.argv[1]; train.main()"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "missing.json")],
        cwd=ROOT,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "FileNotFoundError" in result.stderr


def test_lora_target_modules_compatible_with_t5_and_mt5():
    t5_model = T5ForConditionalGeneration(
        T5Config(
            vocab_size=32,
            d_model=8,
            d_kv=4,
            d_ff=16,
            num_layers=1,
            num_heads=2,
            decoder_start_token_id=0,
        )
    )
    mt5_model = MT5ForConditionalGeneration(
        MT5Config(
            vocab_size=32,
            d_model=8,
            d_kv=4,
            d_ff=16,
            num_layers=1,
            num_heads=2,
            decoder_start_token_id=0,
        )
    )

    for model in (t5_model, mt5_model):
        peft_model = train.apply_lora(model)
        trainable, total = peft_model.get_nb_trainable_parameters()
        assert 0 < trainable < total
        summary = train.format_trainable_parameters(peft_model)
        assert "trainable params:" in summary

    with pytest.raises(ValueError, match="Missing LoRA target modules"):
        train.verify_lora_target_modules(mt5_model, target_modules=("nonexistent_proj",))


def test_model_checkpoint_default_and_env_override(monkeypatch):
    monkeypatch.delenv(config.MODEL_CHECKPOINT_ENV_VAR, raising=False)
    monkeypatch.setattr(config, "MODEL_CHECKPOINT", "stale/import-time-model")
    assert config.DEFAULT_MODEL_CHECKPOINT == "google/mt5-base"
    assert config.get_model_checkpoint() == config.DEFAULT_MODEL_CHECKPOINT

    monkeypatch.setenv(config.MODEL_CHECKPOINT_ENV_VAR, "custom/korean-seq2seq")
    assert config.get_model_checkpoint() == "custom/korean-seq2seq"
