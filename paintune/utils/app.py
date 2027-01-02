"""표준 추론 함수(infer.MathSolver)를 감싸는 FastAPI 추론 서버."""

import logging
from collections.abc import Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from paintune.utils import config
from paintune.utils.infer import MathSolver

logger = logging.getLogger(__name__)


class SolveRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=config.MAX_QUESTION_LENGTH)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value):
        if isinstance(value, str):
            raw_limit = config.MAX_QUESTION_LENGTH * 2
            if len(value) > raw_limit:
                raise ValueError(f"question exceeds raw length limit ({raw_limit})")
            return value.strip()
        return value


class SolveResponse(BaseModel):
    problem: str
    solution: str


def create_app(solver: Callable[[str], str] | None = None) -> FastAPI:
    """모델을 지연 로딩하거나 주입받은 solver를 호출하는 FastAPI 앱을 생성한다."""
    active_solver = solver if solver is not None else MathSolver().solve
    application = FastAPI(title="확률통계 문제 해결기")

    @application.post("/math-solver", response_model=SolveResponse)
    def solve_math_problem(request: SolveRequest) -> SolveResponse:
        try:
            solution = active_solver(request.question)
        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail="학습된 모델을 찾을 수 없습니다. 먼저 학습을 실행하세요.",
            ) from None
        except Exception:
            logger.exception("문제 풀이 생성 중 예기치 않은 오류가 발생했습니다.")
            raise HTTPException(
                status_code=500,
                detail="문제 풀이 생성 중 오류가 발생했습니다.",
            ) from None
        return SolveResponse(problem=request.question, solution=solution)

    return application


app = create_app()


def get_server_config() -> tuple[str, int]:
    """환경변수 또는 기본값(127.0.0.1:8000)으로 서버 바인딩 설정을 반환한다."""
    return config.get_api_host(), config.get_api_port()


def run_server() -> None:
    import uvicorn

    host, port = get_server_config()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
