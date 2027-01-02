"""학습된 Seq2Seq/LoRA 모델을 로드해 표준 프롬프트로 추론하는 모듈."""

import json
import threading
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM

from paintune.utils import config
from paintune.utils.preprocess import load_tokenizer
from paintune.utils.prompting import build_prompt


def _resolve_adapter_base_checkpoint(model_path: Path) -> str | None:
    adapter_config = json.loads((model_path / "adapter_config.json").read_text(encoding="utf-8"))
    base_name = adapter_config.get("base_model_name_or_path")
    if isinstance(base_name, str) and base_name.strip():
        return base_name.strip()
    return None


def load_trained_model_and_tokenizer(model_dir=None, base_checkpoint=None):
    """저장된 전체 모델 또는 LoRA 어댑터와 토크나이저를 로드한다."""
    model_path = Path(model_dir or config.OUTPUT_DIR)
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model path not found: {model_path}")

    has_adapter = (model_path / "adapter_config.json").exists()
    checkpoint = (
        base_checkpoint
        or (_resolve_adapter_base_checkpoint(model_path) if has_adapter else None)
        or config.get_model_checkpoint()
    )

    if (model_path / "tokenizer_config.json").exists():
        tokenizer = load_tokenizer(str(model_path))
    else:
        tokenizer = load_tokenizer(checkpoint)

    if has_adapter:
        base_model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)
        model = PeftModel.from_pretrained(base_model, str(model_path))
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(str(model_path))

    if hasattr(model, "eval"):
        model.eval()
    return model, tokenizer


def _get_model_device(model):
    if not hasattr(model, "parameters"):
        return None
    try:
        return next(model.parameters()).device
    except StopIteration:
        return None


def predict(model, tokenizer, question: str, max_new_tokens: int | None = None) -> str:
    """단일 질문에 표준 프롬프트를 적용해 모델 생성 결과를 반환한다."""
    prompt = build_prompt(question)
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=config.MAX_INPUT_LENGTH,
    )

    device = _get_model_device(model)
    if device is not None:
        encoded = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }

    generate_kwargs = {
        "max_new_tokens": config.MAX_TARGET_LENGTH if max_new_tokens is None else max_new_tokens,
    }
    if "attention_mask" in encoded:
        generate_kwargs["attention_mask"] = encoded["attention_mask"]

    with torch.no_grad():
        output = model.generate(encoded["input_ids"], **generate_kwargs)
    return tokenizer.decode(output[0], skip_special_tokens=True)


class MathSolver:
    """지연 로딩과 테스트 주입을 지원하는 스레드 안전 추론 래퍼."""

    def __init__(self, loader=load_trained_model_and_tokenizer, model=None, tokenizer=None):
        if (model is None) != (tokenizer is None):
            raise ValueError("Both model and tokenizer must be provided together, or neither.")
        self._loader = loader
        self._model = model
        self._tokenizer = tokenizer
        self._lock = threading.Lock()

    def solve(self, question: str) -> str:
        with self._lock:
            if self._model is None or self._tokenizer is None:
                self._model, self._tokenizer = self._loader()
            return predict(self._model, self._tokenizer, question)


if __name__ == "__main__":
    model, tokenizer = load_trained_model_and_tokenizer()
    test_question = "동전을 5번 던질 때, 앞면이 3번 나올 확률은?"
    result = predict(model, tokenizer, test_question)
    print("문제:", test_question)
    print("예측 답:", result)
