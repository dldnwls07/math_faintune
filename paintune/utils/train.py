"""확률·통계 Seq2Seq LoRA 학습 진입점."""

import json

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSeq2SeqLM, Seq2SeqTrainer, Seq2SeqTrainingArguments

from paintune.utils import config
from paintune.utils.config import (
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    OUTPUT_DIR,
    WEIGHT_DECAY,
)
from paintune.utils.custom_metrics import math_accuracy_metric
from paintune.utils.preprocess import decode_token_ids, load_tokenizer, preprocess_function
from paintune.utils.problem_generator import generate_problems

DATA_PATH = config.DATA_PATH


def build_training_args(
    output_dir: str = OUTPUT_DIR,
    model_checkpoint: str | None = None,
) -> Seq2SeqTrainingArguments:
    checkpoint = model_checkpoint or config.get_model_checkpoint()
    cuda_available = torch.cuda.is_available()
    is_mt5 = "mt5" in checkpoint.lower()
    # mT5는 FP16에서 NaN 오버플로 위험이 있으므로 CUDA에서 BF16(지원 시) 또는 FP32를 사용한다.
    use_bf16 = cuda_available and is_mt5 and torch.cuda.is_bf16_supported()
    use_fp16 = cuda_available and not is_mt5

    return Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,  # 평가용 배치 크기
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        logging_steps=10,
        eval_strategy="epoch",  # 평가 전략
        save_strategy="epoch",  # load_best_model_at_end는 평가 전략과 같아야 함
        save_total_limit=2,
        load_best_model_at_end=True,  # 학습 종료 후 가장 좋은 모델 로드
        metric_for_best_model="eval_loss",  # 평가 지표
        predict_with_generate=True,  # 대형 어휘(mT5) logits 텐서 적재 대신 생성 기반 평가
        generation_max_length=config.MAX_TARGET_LENGTH,
        fp16=use_fp16,
        bf16=use_bf16,
    )


def build_lora_config(target_modules=config.LORA_TARGET_MODULES) -> LoraConfig:
    return LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=list(target_modules),
    )


def verify_lora_target_modules(model, target_modules=config.LORA_TARGET_MODULES) -> list[str]:
    """모델에 지정된 LoRA 대상 모듈 이름이 실제로 존재하는지 확인한다."""
    requested = list(target_modules)
    available = {name.split(".")[-1] for name, _ in model.named_modules() if name}
    missing = [module for module in requested if module not in available]
    if missing:
        raise ValueError(f"Missing LoRA target modules on model: {missing}")
    return requested


def apply_lora(model, target_modules=config.LORA_TARGET_MODULES):
    verified_modules = verify_lora_target_modules(model, target_modules)
    return get_peft_model(model, build_lora_config(verified_modules))


def format_trainable_parameters(model) -> str:
    """학습 가능한 파라미터 수와 비율을 문자열로 반환한다."""
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable, total = model.get_nb_trainable_parameters()
    else:
        total = sum(param.numel() for param in model.parameters())
        trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    ratio = 100 * trainable / total if total else 0.0
    return f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {ratio:.4f}"


def _to_numpy(values):
    if hasattr(values, "detach"):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def build_compute_metrics(tokenizer):
    """토큰 ID 또는 logits 예측을 디코딩해 math_accuracy 지표를 계산한다."""

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        pred_array = _to_numpy(predictions)
        if pred_array.ndim == 3:
            pred_array = np.argmax(pred_array, axis=-1)

        pred_texts = decode_token_ids(pred_array, tokenizer)
        label_texts = decode_token_ids(_to_numpy(labels), tokenizer)
        return math_accuracy_metric((pred_texts, label_texts))

    return compute_metrics


def load_splits(path, test_size: float = 0.1, seed: int = 42):
    with open(path, encoding="utf-8") as f:
        rows = json.load(f) + generate_problems()
    # 같은 문제가 학습/평가에 걸치지 않도록 질문 기준으로 중복을 없앤 뒤 나눈다
    problems = {}
    for row in rows:
        problems.setdefault(" ".join(row["question"].split()), row)
    return Dataset.from_list(list(problems.values())).train_test_split(
        test_size=test_size, seed=seed
    )


def main():
    # 1) 데이터셋 로드 및 분할
    splits = load_splits(DATA_PATH)
    train_dataset = splits["train"]
    eval_dataset = splits["test"]

    # 2) 토크나이저 로드
    checkpoint = config.get_model_checkpoint()
    tokenizer = load_tokenizer(checkpoint)

    # 3) 전처리
    train_tokenized = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
    )
    eval_tokenized = eval_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
    )

    # 4) 모델 로드 및 LoRA 적용
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)
    model = apply_lora(model)

    print(f"학습 가능한 파라미터: {format_trainable_parameters(model)}")

    # 5) 학습 설정
    training_args = build_training_args(model_checkpoint=checkpoint)

    # 6) Trainer 생성
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=eval_tokenized,
        processing_class=tokenizer,
        compute_metrics=build_compute_metrics(tokenizer),
    )

    # 7) 학습 시작
    print("학습을 시작합니다...")
    trainer.train()
    print("학습이 완료되었습니다!")

    # 8) 학습된 모델 저장
    trainer.save_model(OUTPUT_DIR)


if __name__ == "__main__":
    main()
