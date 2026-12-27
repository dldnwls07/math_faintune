import json
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import torch
from datasets import Dataset
from transformers import AutoModelForSeq2SeqLM, TrainingArguments, Trainer
from paintune.utils.config import (
    MODEL_CHECKPOINT, DATA_PATH, OUTPUT_DIR, BATCH_SIZE, NUM_EPOCHS,
    LEARNING_RATE, WEIGHT_DECAY
)
from paintune.utils.preprocess import load_tokenizer, preprocess_function
from paintune.utils.problem_generator import generate_problems
from peft import get_peft_model, LoraConfig, TaskType

def build_training_args(output_dir=OUTPUT_DIR):
    return TrainingArguments(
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
        fp16=torch.cuda.is_available(),  # 16비트 정밀도는 GPU에서만
    )

def load_splits(path, test_size=0.1, seed=42):
    with open(path, encoding="utf-8") as f:
        rows = json.load(f) + generate_problems()
    # 같은 문제가 학습/평가에 걸치지 않도록 질문 기준으로 중복을 없앤 뒤 나눈다
    problems = {}
    for row in rows:
        problems.setdefault(" ".join(row["question"].split()), row)
    return Dataset.from_list(list(problems.values())).train_test_split(test_size=test_size, seed=seed)

def main():
    # 1) 데이터셋 로드 및 분할
    splits = load_splits(DATA_PATH)
    train_dataset = splits["train"]
    eval_dataset = splits["test"]

    # 2) 토크나이저 로드
    tokenizer = load_tokenizer(MODEL_CHECKPOINT)

    # 3) 전처리
    train_tokenized = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True  # 대규모 데이터셋에 더 효율적
    )
    eval_tokenized = eval_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True
    )

    # 4) 모델 로드
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT)

    # LoRA 설정
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8,  # LoRA의 랭크
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q", "v"]  # T5 모델의 Attention 모듈
    )

    # LoRA 모델로 변환
    model = get_peft_model(model, peft_config)

    # 학습 가능한 파라미터만 표시
    print(f"학습 가능한 파라미터: {model.print_trainable_parameters()}")

    # 5) 학습 설정
    training_args = build_training_args()

    # 6) Trainer 생성
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=eval_tokenized,
        processing_class=tokenizer
    )

    # 7) 학습 시작
    print("학습을 시작합니다...")
    trainer.train()
    print("학습이 완료되었습니다!")

    # 8) 학습된 모델 저장
    trainer.save_model(OUTPUT_DIR)

if __name__ == "__main__":
    main()
