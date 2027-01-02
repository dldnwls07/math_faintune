"""정답 추출, 안전한 수치 정규화 및 평가 지표 연결을 검증한다."""

import numpy as np
import pytest

from paintune.utils import custom_metrics, train


class SpyBatchTokenizer:
    pad_token_id = 0

    def __init__(self):
        self.seen_batches = []

    def batch_decode(self, sequences, skip_special_tokens=True):
        self.seen_batches.append(sequences)
        mapping = {2: "답: 5/16", 3: "답: 0.3125", 4: "답: 1/2"}
        return [mapping.get(next((tok for tok in row if tok != 0), 0), "") for row in sequences]


@pytest.mark.parametrize(
    ("pred", "ref"),
    [
        ("10", "10.0"),
        ("10.00", "+10"),
        ("5/16", "0.3125"),
        ("10/32", "5 / 16"),
        ("0.7", "7/10"),
        ("2.1", "21/10"),
        ("1/3", "2/6"),
        ("-0.0", "0"),
        ("0", "0/5"),
        ("-5/16", "-0.3125"),
        ("-5/16", "5/-16"),
        ("\u22120.5", "-1/2"),
    ],
)
def test_numeric_and_fraction_equivalence(pred, ref):
    assert custom_metrics.is_equivalent_answer(pred, ref)
    assert custom_metrics.normalize_math_answer(pred) == custom_metrics.normalize_math_answer(ref)


@pytest.mark.parametrize("bad_expr", ["1/0", "0/0", "5/0.0", "1/2/3"])
def test_division_by_zero_and_malformed_fractions_do_not_crash(bad_expr):
    assert custom_metrics.parse_math_value(bad_expr) is None
    assert not custom_metrics.is_equivalent_answer(bad_expr, "0")
    assert not custom_metrics.is_equivalent_answer(bad_expr, "1")
    assert custom_metrics.normalize_math_answer(bad_expr) == bad_expr.lower()


@pytest.mark.parametrize(
    "unsafe_or_edge",
    ["NaN", "Infinity", "-Infinity", "1e99999999", "__import__('os').system('id')", "", "   "],
)
def test_unsafe_or_nonfinite_inputs_are_rejected_safely(unsafe_or_edge):
    assert custom_metrics.parse_math_value(unsafe_or_edge) is None
    assert not custom_metrics.is_equivalent_answer(unsafe_or_edge, "1")


def test_extract_final_answer_edge_cases():
    assert custom_metrics.extract_final_answer("풀이 과정: C(5,3)/32\n답: 5/16") == "5/16"
    assert custom_metrics.extract_final_answer("답: 1/2\n수정 답: 3/4") == "3/4"
    assert custom_metrics.extract_final_answer("5/16") == "5/16"
    assert custom_metrics.extract_final_answer("답:   ") == ""


def test_math_accuracy_metric_cases():
    assert custom_metrics.math_accuracy_metric(([], [])) == {"math_accuracy": 0.0}
    with pytest.raises(ValueError, match="same length"):
        custom_metrics.math_accuracy_metric((["1"], ["1", "2"]))

    result = custom_metrics.math_accuracy_metric(
        (
            ["풀이: x\n답: 10.0", "답: 0.3125", "답: 1/0", "답: 1/3"],
            ["답: 10", "답: 5/16", "답: 0", "답: 1/2"],
        )
    )
    assert result["math_accuracy"] == pytest.approx(0.5)


def test_build_compute_metrics_replaces_negative_ids_and_handles_logits():
    tokenizer = SpyBatchTokenizer()
    compute_metrics = train.build_compute_metrics(tokenizer)

    pred_ids = np.array([[2, -100, 0], [4, -100, 0]])
    label_ids = np.array([[3, -100, 0], [3, -100, 0]])
    result = compute_metrics((pred_ids, label_ids))
    assert result["math_accuracy"] == pytest.approx(0.5)

    for batch in tokenizer.seen_batches:
        assert all(tok >= 0 for row in batch for tok in row)

    logits = np.zeros((2, 2, 5))
    logits[0, 0, 2] = 10.0
    logits[1, 0, 3] = 10.0
    tuple_result = compute_metrics(((logits, None), label_ids))
    assert tuple_result["math_accuracy"] == pytest.approx(1.0)
