"""FastAPI 엔드포인트의 추론 연동, 입력 검증, 지연 로딩 및 기본 호스트 설정을 검증한다."""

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
        {"question": ""},
        {"question": "   "},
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


def test_server_config_defaults_to_localhost_and_supports_env_overrides(monkeypatch):
    monkeypatch.delenv(config.API_HOST_ENV_VAR, raising=False)
    monkeypatch.delenv(config.API_PORT_ENV_VAR, raising=False)
    assert app_module.get_server_config() == ("127.0.0.1", 8000)

    monkeypatch.setenv(config.API_HOST_ENV_VAR, "127.0.0.2")
    monkeypatch.setenv(config.API_PORT_ENV_VAR, "9001")
    assert app_module.get_server_config() == ("127.0.0.2", 9001)

    monkeypatch.setenv(config.API_PORT_ENV_VAR, "70000")
    with pytest.raises(ValueError, match="between 1 and 65535"):
        app_module.get_server_config()
