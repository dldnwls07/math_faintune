"""학습·추론·API가 함께 사용하는 프롬프트 및 타깃 문장 규칙 (표준 라이브러리 전용)."""

PROBABILITY_KEYWORDS = ("확률", "probability", "경우의 수")
STATISTICS_KEYWORDS = ("통계", "statistics", "평균", "분산")


def build_prompt(question: str) -> str:
    """문제 유형에 맞는 단일 표준 입력 프롬프트를 생성한다."""
    cleaned = "" if question is None else str(question).strip()
    lower = cleaned.lower()
    if any(term in lower for term in PROBABILITY_KEYWORDS):
        return f"확률 문제: {cleaned} 확률 공식을 이용하여 풀이하시오."
    if any(term in lower for term in STATISTICS_KEYWORDS):
        return f"통계 문제: {cleaned} 통계 개념을 이용하여 풀이하시오."
    return f"수학 문제: {cleaned}"


def build_target(answer: str, explanation: str = "") -> str:
    """실제 풀이와 최종 정답을 결합한 학습 타깃 문자열을 생성한다."""
    ans = "" if answer is None else str(answer).strip()
    exp = "" if explanation is None else str(explanation).strip()
    if exp:
        return f"풀이 과정: {exp}\n답: {ans}"
    return f"답: {ans}"
