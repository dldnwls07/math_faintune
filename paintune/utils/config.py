# paintune/utils/config.py
import os
from pathlib import Path

# 모델 관련 설정값
DEFAULT_MODEL_CHECKPOINT = "google/mt5-base"
MODEL_CHECKPOINT_ENV_VAR = "MATH_FAINTUNE_MODEL"
MODEL_CHECKPOINT = (
    os.environ.get(MODEL_CHECKPOINT_ENV_VAR, "").strip() or DEFAULT_MODEL_CHECKPOINT
)

# 저장소 안의 데이터 (실행 위치와 무관)
DATA_PATH = str(Path(__file__).resolve().parents[1] / "data" / "hakttong_dataset_fixed.json")

OUTPUT_DIR = "./results_math_specialized"
BATCH_SIZE = 6  # GPU 메모리에 맞게 조정
NUM_EPOCHS = 5  # 더 많은 에폭
LEARNING_RATE = 2e-5  # 더 작은 학습률로 세밀한 학습
WEIGHT_DECAY = 0.01  # 과적합 방지

# T5/mT5 Attention 투영 계층은 공통으로 q, v 모듈 이름을 사용한다.
LORA_TARGET_MODULES = ("q", "v")
MAX_INPUT_LENGTH = 256
MAX_TARGET_LENGTH = 128

# 추론 API 서버 설정
DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
API_HOST_ENV_VAR = "MATH_FAINTUNE_API_HOST"
API_PORT_ENV_VAR = "MATH_FAINTUNE_API_PORT"
MAX_QUESTION_LENGTH = 500


def get_model_checkpoint() -> str:
    """환경변수를 우선 적용해 사용할 모델 체크포인트를 반환한다."""
    return os.environ.get(MODEL_CHECKPOINT_ENV_VAR, "").strip() or DEFAULT_MODEL_CHECKPOINT


def get_api_host() -> str:
    """환경변수를 우선 적용해 API 바인딩 호스트를 반환한다."""
    return os.environ.get(API_HOST_ENV_VAR, "").strip() or DEFAULT_API_HOST


def get_api_port() -> int:
    """환경변수를 우선 적용해 API 바인딩 포트를 반환하고 범위를 검증한다."""
    raw = os.environ.get(API_PORT_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_API_PORT
    try:
        port = int(raw)
    except ValueError:
        raise ValueError(
            f"{API_PORT_ENV_VAR} must be an integer between 1 and 65535, got {raw!r}"
        ) from None
    if not 1 <= port <= 65535:
        raise ValueError(
            f"{API_PORT_ENV_VAR} must be an integer between 1 and 65535, got {port}"
        )
    return port
