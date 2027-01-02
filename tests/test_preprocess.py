"""전처리 마스킹, 실제 explanation 반영, 프롬프트 단일화 및 계층 경계를 검증한다."""

import ast
from pathlib import Path

import torch

from paintune.utils import config, infer, preprocess, prompting

ROOT = Path(__file__).resolve().parents[1]
DOMAIN_FILES = (
    "paintune/utils/problem_generator.py",
    "paintune/utils/prompting.py",
    "paintune/utils/custom_metrics.py",
)
FORBIDDEN_DOMAIN_IMPORTS = {
    "transformers",
    "torch",
    "datasets",
    "peft",
    "fastapi",
    "uvicorn",
    "pydantic",
    "numpy",
}
FORBIDDEN_APP_IMPORTS = {"langserve", "langchain_core"}


class RecordingTokenizer:
    def __init__(self, pad_token_id=0):
        self.pad_token_id = pad_token_id
        self.calls = []

    def __call__(self, texts, max_length=16, truncation=True, padding="max_length", **kwargs):
        self.calls.append(texts)
        if isinstance(texts, str):
            return {"input_ids": torch.tensor([[3, 4]]), "attention_mask": torch.tensor([[1, 1]])}
        pad_id = 0 if self.pad_token_id is None else self.pad_token_id
        input_ids = []
        attention_mask = []
        for idx in range(len(texts)):
            real_len = min(max_length, 3 + idx)
            pad_len = max_length - real_len
            input_ids.append([10 + j for j in range(real_len)] + [pad_id] * pad_len)
            attention_mask.append([1] * real_len + [0] * pad_len)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def decode(self, token_ids, skip_special_tokens=True):
        return "풀이 과정: 예시\n답: 5/16"


class DummyModel:
    def generate(self, input_ids, **kwargs):
        return torch.tensor([[7, 8]])


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_mask_label_padding_handles_falsy_zero_pad_token_id():
    masked = preprocess.mask_label_padding(
        [[5, 6, 0, 0], [0, 7, 8, 9]],
        pad_token_id=0,
        attention_mask=[[1, 1, 0, 0], [1, 1, 1, 0]],
    )
    assert masked == [[5, 6, -100, -100], [-100, 7, 8, -100]]


def test_mask_label_padding_uses_attention_mask_when_pad_id_none():
    masked = preprocess.mask_label_padding(
        [[5, 6, 0, 0]],
        pad_token_id=None,
        attention_mask=[[1, 1, 0, 0]],
    )
    assert masked == [[5, 6, -100, -100]]


def test_preprocess_uses_real_explanation_and_masks_labels():
    tokenizer = RecordingTokenizer(pad_token_id=0)
    examples = {
        "question": ["동전을 5번 던질 때, 앞면이 3번 나올 확률은?", "평균을 구하시오."],
        "answer": ["5/16", "3"],
        "explanation": ["B(5,0.5)에서 P(X=3)=10/32=5/16", ""],
    }

    encoded = preprocess.preprocess_function(
        examples, tokenizer, max_input_length=8, max_target_length=6
    )
    input_texts, target_texts = tokenizer.calls

    assert input_texts == [prompting.build_prompt(q) for q in examples["question"]]
    assert target_texts[0] == "풀이 과정: B(5,0.5)에서 P(X=3)=10/32=5/16\n답: 5/16"
    assert target_texts[1] == "답: 3"
    assert all("이 문제를 단계별로 접근해보면" not in text for text in target_texts)
    assert encoded["labels"][0] == [10, 11, 12, -100, -100, -100]
    assert encoded["labels"][1] == [10, 11, 12, 13, -100, -100]


def test_prompt_unified_between_preprocess_and_infer():
    question = "주사위를 두 번 던질 때, 합이 7이 될 확률은?"
    expected_prompt = prompting.build_prompt(question)

    prep_tokenizer = RecordingTokenizer(pad_token_id=0)
    preprocess.preprocess_function(
        {"question": [question], "answer": ["1/6"], "explanation": ["6/36=1/6"]},
        prep_tokenizer,
    )
    assert prep_tokenizer.calls[0] == [expected_prompt]

    infer_tokenizer = RecordingTokenizer(pad_token_id=0)
    infer.predict(DummyModel(), infer_tokenizer, question)
    assert infer_tokenizer.calls[0] == expected_prompt


def test_architecture_boundaries_and_file_length():
    for rel_path in DOMAIN_FILES:
        roots = _imported_roots(ROOT / rel_path)
        assert not (roots & FORBIDDEN_DOMAIN_IMPORTS), f"{rel_path}: {roots & FORBIDDEN_DOMAIN_IMPORTS}"

    app_path = ROOT / "paintune/utils/app.py"
    app_source = app_path.read_text(encoding="utf-8")
    app_roots = _imported_roots(app_path)
    assert not (app_roots & FORBIDDEN_APP_IMPORTS)
    assert "text2text-generation" not in app_source
    assert "RunnablePassthrough" not in app_source
    assert "pipeline(" not in app_source

    for py_file in (ROOT / "paintune").rglob("*.py"):
        line_count = len(py_file.read_text(encoding="utf-8").splitlines())
        assert line_count <= 600, f"{py_file} exceeds 600 lines ({line_count})"

    assert config.MAX_INPUT_LENGTH > 0
    assert config.MAX_TARGET_LENGTH > 0
