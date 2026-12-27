"""학습 스크립트가 시작되는지 확인한다. 가중치를 내려받거나 학습하지 않는다."""
import os
import subprocess
import sys
from pathlib import Path

import torch
from transformers import T5Config, T5ForConditionalGeneration, Trainer

from paintune.utils import config, train

ROOT = Path(__file__).resolve().parents[1]


def fake_tokenizer(texts, max_length, **kwargs):
    return {
        "input_ids": [[2] * max_length for _ in texts],
        "attention_mask": [[1] * max_length for _ in texts],
    }


def test_training_args_on_cpu(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = train.build_training_args(output_dir=str(tmp_path))

    assert args.fp16 is False
    assert args.eval_strategy == args.save_strategy == "epoch"
    assert args.learning_rate == config.LEARNING_RATE
    assert args.weight_decay == config.WEIGHT_DECAY


def test_main_wires_up_to_evaluation(monkeypatch, tmp_path):
    """작은 무작위 T5로 main()을 돌린다. train()은 순전파만 하는 evaluate()로 바꾼다."""
    tiny = T5ForConditionalGeneration(T5Config(
        vocab_size=32, d_model=8, d_kv=4, d_ff=16, num_layers=1, num_heads=2,
        decoder_start_token_id=0,
    ))
    metrics = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "load_tokenizer", lambda _: fake_tokenizer)
    monkeypatch.setattr(train.AutoModelForSeq2SeqLM, "from_pretrained", lambda _: tiny)
    monkeypatch.setattr(Trainer, "train", lambda self: metrics.update(self.evaluate()))
    monkeypatch.setattr(Trainer, "save_model", lambda self, *a: None)

    train.main()

    assert "eval_loss" in metrics  # metric_for_best_model이 실제로 만들어져야 한다


def test_bad_data_path_exits_nonzero(tmp_path):
    code = (
        "import sys; from paintune.utils import train; "
        "train.DATA_PATH = sys.argv[1]; train.main()"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "missing.json")],
        cwd=ROOT, env={**os.environ, "HF_HUB_OFFLINE": "1"},
        capture_output=True, text=True,
    )

    assert result.returncode != 0
    assert "FileNotFoundError" in result.stderr
