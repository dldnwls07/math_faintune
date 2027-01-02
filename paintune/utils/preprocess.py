"""토크나이저 로딩, 학습용 전처리, 라벨 패딩 마스킹 및 디코딩."""

from transformers import AutoTokenizer

from paintune.utils import config
from paintune.utils.prompting import build_prompt, build_target

LABEL_IGNORE_INDEX = -100


def _unwrap_text(value) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    if value is None:
        return ""
    return str(value)


def load_tokenizer(model_checkpoint: str):
    return AutoTokenizer.from_pretrained(model_checkpoint)


def mask_label_padding(label_ids, pad_token_id, attention_mask=None):
    """패딩 위치의 라벨 토큰을 손실 제외 인덱스(-100)로 바꾼다."""
    masked_batch = []
    for row_idx, row in enumerate(label_ids):
        mask_row = attention_mask[row_idx] if attention_mask is not None else None
        masked_row = []
        for col_idx, token_id in enumerate(row):
            is_pad_token = pad_token_id is not None and token_id == pad_token_id
            is_masked = mask_row is not None and mask_row[col_idx] == 0
            masked_row.append(LABEL_IGNORE_INDEX if (is_pad_token or is_masked) else token_id)
        masked_batch.append(masked_row)
    return masked_batch


def preprocess_function(
    examples,
    tokenizer,
    max_input_length: int | None = None,
    max_target_length: int | None = None,
):
    """확률·통계 문제를 표준 프롬프트와 실제 풀이 기반 타깃으로 토큰화한다."""
    questions = examples["question"]
    answers = examples["answer"]
    explanations = examples.get("explanation")

    input_texts = []
    target_texts = []

    for i in range(len(questions)):
        question = _unwrap_text(questions[i])
        answer = _unwrap_text(answers[i])
        explanation = _unwrap_text(explanations[i]) if explanations is not None else ""

        input_texts.append(build_prompt(question))
        target_texts.append(build_target(answer=answer, explanation=explanation))

    model_inputs = tokenizer(
        input_texts,
        max_length=config.MAX_INPUT_LENGTH if max_input_length is None else max_input_length,
        truncation=True,
        padding="max_length",
    )

    labels = tokenizer(
        target_texts,
        max_length=config.MAX_TARGET_LENGTH if max_target_length is None else max_target_length,
        truncation=True,
        padding="max_length",
    )

    model_inputs["labels"] = mask_label_padding(
        labels["input_ids"],
        pad_token_id=getattr(tokenizer, "pad_token_id", None),
        attention_mask=labels.get("attention_mask"),
    )
    return model_inputs


def decode_token_ids(token_ids, tokenizer) -> list[str]:
    """음수 마스킹 인덱스(-100 등)를 pad 토큰 ID로 복원한 뒤 일괄 디코딩한다."""
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    replacement = pad_token_id if pad_token_id is not None else 0

    if hasattr(token_ids, "detach"):
        rows = token_ids.detach().cpu().tolist()
    elif hasattr(token_ids, "tolist"):
        rows = token_ids.tolist()
    else:
        rows = token_ids

    cleaned_rows = []
    for row in rows:
        if not isinstance(row, (list, tuple)):
            raise ValueError("token_ids must be a 2D batch of token IDs")
        cleaned_rows.append(
            [replacement if int(token_id) < 0 else int(token_id) for token_id in row]
        )
    return tokenizer.batch_decode(cleaned_rows, skip_special_tokens=True)
