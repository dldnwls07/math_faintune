"""FastAPI 엔드포인트의 추론 연동, 입력 검증, 지연 로딩 및 기본 호스트 설정을 검증한다."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from paintune.utils import app as app_module
from paintune.utils import config, infer, prompting


class FakeAPITokenizer:
    def __init__(self):
        self.prompts = []

    def __call__(self, text, return_tensors="pt", truncation=True, max_length=256):
        self.prompts.append(text)
        return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

    def decode(self, token_ids, skip_special_tokens=True):
        return "풀이 과정: B(5,0.5)에서 10/32\n답: 5/16"


class FakeAPIModel:
    def generate(self, input_ids, **kwargs):
        return torch.tensor([[9, 10]])


def test_post_math_solver_returns_solution_with_unified_prompt():
    tokenizer = FakeAPITokenizer()
    solver = infer.MathSolver(model=FakeAPIModel(), tokenizer=tokenizer)
    client = TestClient(app_module.create_app(solver=solver.solve))

    question = "동전을 5번 던질 때, 앞면이 3번 나올 확률은?"
    response = client.post("/math-solver", json={"question": f"  {question}  "})

    assert response.status_code == 200
    body = response.json()
    assert body["problem"] == question
    assert body["solution"] == "풀이 과정: B(5,0.5)에서 10/32\n답: 5/16"
    assert body["solution"] != body["problem"]
    assert tokenizer.prompts == [prompting.build_prompt(question)]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "가" * (config.MAX_QUESTION_LENGTH + 1)},
        {"question": " " * (config.MAX_QUESTION_LENGTH * 2 + 1) + "가"},
        {"question": ""},
        {"question": "   "},
        {"question": 123},
        {"question": None},
        {},
    ],
)
def test_post_math_solver_rejects_invalid_inputs_with_422(payload):
    client = TestClient(app_module.create_app(solver=lambda q: "답: 1"))
    response = client.post("/math-solver", json=payload)
    assert response.status_code == 422


def test_math_solver_lazy_loads_once_across_requests():
    load_calls = 0

    def fake_loader():
        nonlocal load_calls
        load_calls += 1
        return FakeAPIModel(), FakeAPITokenizer()

    solver = infer.MathSolver(loader=fake_loader)
    client = TestClient(app_module.create_app(solver=solver.solve))

    assert load_calls == 0
    first = client.post("/math-solver", json={"question": "평균을 구하시오."})
    second = client.post("/math-solver", json={"question": "분산을 구하시오."})

    assert first.status_code == 200
    assert second.status_code == 200
    assert load_calls == 1


def test_post_math_solver_handles_missing_model_and_internal_errors():
    def missing_solver(_question):
        raise FileNotFoundError("/secret/internal/path/model.bin")

    missing_client = TestClient(app_module.create_app(solver=missing_solver))
    missing_resp = missing_client.post("/math-solver", json={"question": "합이 7일 확률은?"})
    assert missing_resp.status_code == 503
    assert "/secret/internal/path" not in missing_resp.text

    def failing_solver(_question):
        raise RuntimeError("sensitive internal traceback detail")

    failing_client = TestClient(app_module.create_app(solver=failing_solver))
    failing_resp = failing_client.post("/math-solver", json={"question": "합이 7일 확률은?"})
    assert failing_resp.status_code == 500
    assert "sensitive internal traceback detail" not in failing_resp.text


def test_math_solver_rejects_partial_injection():
    with pytest.raises(ValueError, match="together"):
        infer.MathSolver(model=FakeAPIModel())
    with pytest.raises(ValueError, match="together"):
        infer.MathSolver(tokenizer=FakeAPITokenizer())


def test_load_trained_model_and_tokenizer_adapter_and_full(monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError):
        infer.load_trained_model_and_tokenizer(model_dir=tmp_path / "missing")

    calls = []

    class DummyLoadedModel:
        def __init__(self, label):
            self.label = label
            self.eval_called = False

        def eval(self):
            self.eval_called = True

    monkeypatch.setattr(infer, "load_tokenizer", lambda name: (calls.append(("tok", name)) or name))
    monkeypatch.setattr(
        infer.AutoModelForSeq2SeqLM,
        "from_pretrained",
        lambda name: (calls.append(("base", name)) or DummyLoadedModel(name)),
    )
    monkeypatch.setattr(
        infer.PeftModel,
        "from_pretrained",
        lambda base, path: (
            calls.append(("peft", base.label, path)) or DummyLoadedModel("peft")
        ),
    )

    # 어댑터에 base_model_name_or_path가 있으면 환경변수 없이도 해당 체크포인트를 사용한다.
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "google/flan-t5-base"}), encoding="utf-8"
    )
    model, tokenizer = infer.load_trained_model_and_tokenizer(model_dir=adapter_dir)
    assert model.eval_called is True
    assert tokenizer == "google/flan-t5-base"
    assert calls == [
        ("tok", "google/flan-t5-base"),
        ("base", "google/flan-t5-base"),
        ("peft", "google/flan-t5-base", str(adapter_dir)),
    ]

    # base_model_name_or_path가 비어 있고 tokenizer_config.json이 있으면 로컬 토크나이저와 기본 체크포인트로 폴백한다.
    calls.clear()
    adapter_fallback_dir = tmp_path / "adapter_fallback"
    adapter_fallback_dir.mkdir()
    (adapter_fallback_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": ""}), encoding="utf-8"
    )
    (adapter_fallback_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    infer.load_trained_model_and_tokenizer(model_dir=adapter_fallback_dir)
    assert calls == [
        ("tok", str(adapter_fallback_dir)),
        ("base", config.DEFAULT_MODEL_CHECKPOINT),
        ("peft", config.DEFAULT_MODEL_CHECKPOINT, str(adapter_fallback_dir)),
    ]

    # 전체 모델 디렉터리는 해당 경로에서 모델과 토크나이저를 모두 로드한다.
    calls.clear()
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    (full_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    full_model, full_tok = infer.load_trained_model_and_tokenizer(model_dir=full_dir)
    assert full_model.eval_called is True
    assert full_tok == str(full_dir)
    assert calls == [("tok", str(full_dir)), ("base", str(full_dir))]


def test_server_config_defaults_to_localhost_and_supports_env_overrides(monkeypatch):
    monkeypatch.delenv(config.API_HOST_ENV_VAR, raising=False)
    monkeypatch.delenv(config.API_PORT_ENV_VAR, raising=False)
    assert app_module.get_server_config() == ("127.0.0.1", 8000)

    monkeypatch.setenv(config.API_HOST_ENV_VAR, "127.0.0.2")
    monkeypatch.setenv(config.API_PORT_ENV_VAR, "9001")
    assert app_module.get_server_config() == ("127.0.0.2", 9001)

    for bad_port in ("0", "-1", "70000", "abc"):
        monkeypatch.setenv(config.API_PORT_ENV_VAR, bad_port)
        with pytest.raises(ValueError, match=config.API_PORT_ENV_VAR):
            app_module.get_server_config()
