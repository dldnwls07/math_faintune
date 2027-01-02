"""수학 정답 추출, 안전한 유리수 정규화 및 정확도 지표 (표준 라이브러리 전용)."""

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

MAX_NUMERIC_TOKEN_LEN = 64
_DECIMAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_ANSWER_MARKER_RE = re.compile(r"답\s*:\s*(.*)$", re.MULTILINE)


def extract_final_answer(text: str) -> str:
    """출력 문자열에서 마지막 '답:' 뒤의 최종 답변을 추출한다."""
    raw = "" if text is None else str(text)
    matches = _ANSWER_MARKER_RE.findall(raw)
    if matches:
        return matches[-1].strip()
    return raw.strip()


def _parse_finite_decimal(token: str) -> Decimal | None:
    cleaned = token.strip().replace("\u2212", "-")
    if not cleaned or len(cleaned) > MAX_NUMERIC_TOKEN_LEN or not _DECIMAL_RE.fullmatch(cleaned):
        return None
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def parse_math_value(answer: str) -> Fraction | None:
    """정수·소수·분수 문자열을 eval 없이 안전한 Fraction으로 파싱한다."""
    raw = "" if answer is None else str(answer).strip().replace("\u2212", "-")
    if not raw:
        return None

    cleaned = re.sub(r"\s*/\s*", "/", raw)
    if "/" in cleaned:
        parts = cleaned.split("/")
        if len(parts) != 2:
            return None
        numerator = _parse_finite_decimal(parts[0])
        denominator = _parse_finite_decimal(parts[1])
        if numerator is None or denominator is None or denominator == 0:
            return None
        return Fraction(numerator) / Fraction(denominator)

    value = _parse_finite_decimal(cleaned)
    return Fraction(value) if value is not None else None


def normalize_math_answer(answer: str) -> str:
    """수치 답변을 기약분수·정수 문자열로 정규화하고 파싱 불가 시 공백 제거 소문자로 반환한다."""
    value = parse_math_value(answer)
    if value is not None:
        return str(value)
    raw = "" if answer is None else str(answer)
    return re.sub(r"\s+", "", raw).lower()


def is_equivalent_answer(prediction: str, reference: str) -> bool:
    """두 답변의 수치적 동등성(분수·소수·정수)을 비교한다."""
    pred_answer = extract_final_answer(prediction)
    ref_answer = extract_final_answer(reference)

    pred_value = parse_math_value(pred_answer)
    ref_value = parse_math_value(ref_answer)
    if pred_value is not None and ref_value is not None:
        return pred_value == ref_value
    if pred_value is not None or ref_value is not None:
        return False

    norm_pred = normalize_math_answer(pred_answer)
    norm_ref = normalize_math_answer(ref_answer)
    return bool(norm_ref) and norm_pred == norm_ref


def math_accuracy_metric(eval_pred) -> dict[str, float]:
    """디코딩된 (예측 문자열 목록, 정답 문자열 목록)의 정답률을 계산한다."""
    predictions, labels = eval_pred
    preds = list(predictions)
    refs = list(labels)
    if len(preds) != len(refs):
        raise ValueError("predictions and labels must have the same length")
    if not refs:
        return {"math_accuracy": 0.0}

    correct = sum(1 for pred, ref in zip(preds, refs) if is_equivalent_answer(pred, ref))
    return {"math_accuracy": correct / len(refs)}
