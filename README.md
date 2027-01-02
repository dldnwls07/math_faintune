# math_faintune

한국어 확률·통계 문제를 `google/mt5-base` + LoRA로 학습하고, 동일한 프롬프트 규칙으로 CLI·FastAPI 추론을 제공하는 Python 프로젝트입니다.

> 이름 혼재 안내: 저장소 이름은 `math_faintune`, 패키지 배포 이름은 `math-faintune`, Python 패키지 이름은 `paintune`입니다.

## 현재 상태와 한계

- **실제 GPU 재학습 결과와 성능 수치는 아직 없습니다.** 이 저장소에는 학습 완료된 가중치, 로그, 정확도 벤치마크가 포함되지 않습니다.
- 오프라인 단위·배선 테스트는 통과했으나, 다음 항목은 가중치 다운로드 및 GPU 실행이 필요하므로 아직 확인하지 못했습니다.
  - 실제 `google/mt5-base` 토크나이저의 한국어 왕복 변환 및 입력/타깃 토큰 길이 제한(`256`/`128`) 절단 여부
  - 실제 GPU 재학습 결과, 추론 품질, 성능 지표
  - CUDA 환경에서의 정밀도 동작(`mt5`는 FP16을 비활성화하고 BF16 지원 시 BF16, 미지원 시 FP32 사용)
- 평가 데이터는 학습 데이터와 **유형이 같고 숫자만 다른 문제**로 분할됩니다. 따라서 `eval_loss`와 `eval_math_accuracy`는 일반화 성능의 근거로 사용할 수 없습니다.
- 원본 데이터(`paintune/data/hakttong_dataset_fixed.json`) 8건의 원래 출처와 사용 권한은 저장소에 별도 근거가 없습니다.

## 구조

| 경로 | 역할 |
|---|---|
| `paintune/utils/prompting.py` | 학습·추론·API 공용 입력 프롬프트·타깃 생성 (표준 라이브러리 전용) |
| `paintune/utils/problem_generator.py` | 매개변수 기반 확률·통계 문제·정답·풀이 생성 (표준 라이브러리 전용) |
| `paintune/utils/custom_metrics.py` | `eval` 없는 안전한 유리수 정규화 및 정확도 지표 (표준 라이브러리 전용) |
| `paintune/utils/config.py` | 모델 체크포인트, 경로, 학습 파라미터, API 호스트/포트 설정 |
| `paintune/utils/preprocess.py` | 토크나이저 로드, `-100` 라벨 마스킹, 실제 `explanation` 반영, 디코딩 |
| `paintune/utils/train.py` | `Seq2SeqTrainer` + LoRA 학습 진입점 |
| `paintune/utils/infer.py` | 전체 모델/LoRA 어댑터 로드, `predict()`, 지연 로딩 `MathSolver` |
| `paintune/utils/app.py` | FastAPI `POST /math-solver` 추론 서버 |
| `paintune/data/hakttong_dataset_fixed.json` | 중복·출처 표기를 제거한 원본 문제 8개 |
| `tests/` | 데이터 전수 검산, 분할, 전처리·경계, 지표, LoRA·학습 배선, API 오프라인 테스트 |

## 설치

Python 3.11 이상이 필요합니다. 의존성 버전은 `pyproject.toml`에 고정돼 있습니다.

```sh
uv venv -p 3.12 .venv

# 학습·추론 핵심 의존성만 설치
uv pip install -p .venv/bin/python -e .

# FastAPI 추론 서버 의존성 포함
uv pip install -p .venv/bin/python -e '.[api]'

# 테스트 및 API 의존성 전체 설치
uv pip install -p .venv/bin/python -e '.[test]'
```

## 데이터 구성

- `paintune/data/hakttong_dataset_fixed.json`의 고유 원본 문제 8건과 `paintune/utils/problem_generator.py`가 생성하는 합성 문제를 합친 뒤, 공백을 정규화한 질문 문자열 기준으로 중복을 제거해 총 **301개** 고유 문제를 만듭니다.
- `seed=42`로 학습 270건 / 평가 31건으로 분할합니다.
- 모든 데이터 행은 `question`, `answer`, `explanation`만 가지며, `tests/test_data.py`가 생성기 공식을 쓰지 않는 전수 계산으로 정답을 검산합니다.

## 실행 방법

### 1. 오프라인 문법·테스트 검사

모델이나 토크나이저를 내려받지 않고 실행합니다.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m compileall -q paintune tests
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
```

### 2. 학습 (가중치 다운로드·GPU 권장)

기본 모델은 `google/mt5-base`이며, `MATH_FAINTUNE_MODEL` 환경변수로 변경할 수 있습니다. 결과는 `./results_math_specialized`에 저장됩니다.

```sh
.venv/bin/python -m paintune.utils.train
# 모델 변경 예시:
MATH_FAINTUNE_MODEL=google/mt5-small .venv/bin/python -m paintune.utils.train
```

### 3. CLI 추론

학습 결과(`./results_math_specialized`)가 있어야 실행됩니다. LoRA 어댑터인 경우 `adapter_config.json`의 `base_model_name_or_path`를 우선 사용합니다.

```sh
.venv/bin/python -m paintune.utils.infer
```

### 4. FastAPI 추론 서버

기본 바인딩 주소는 `127.0.0.1:8000`입니다. 모델은 첫 요청 시 지연 로딩됩니다.

```sh
.venv/bin/python -m paintune.utils.app
# 바인딩 주소·포트 변경 예시:
MATH_FAINTUNE_API_HOST=127.0.0.1 MATH_FAINTUNE_API_PORT=8080 .venv/bin/python -m paintune.utils.app
```

요청 예시:

```sh
curl -X POST http://127.0.0.1:8000/math-solver \
  -H 'Content-Type: application/json' \
  -d '{"question": "동전을 5번 던질 때, 앞면이 3번 나올 확률은?"}'
```

- 입력 `question`은 앞뒤 공백 제거 후 1~500자(공백 포함 원문 최대 1000자)여야 하며, 위반 시 HTTP `422`를 반환합니다.
- 학습된 모델 경로가 없으면 `503`, 내부 오류 시 상세 정보 노출 없이 `500`을 반환합니다.

## 로컬 Git 훅 (선택)

저장소에는 `.github/workflows/` 대신 로컬 검사 훅 `.githooks/pre-push`가 포함돼 있습니다. 훅은 `.github/workflows/` 부재, 추적 중인 `.history/` 파일 0건(push 대상 커밋 트리 포함, 대소문자 무시), 현재 체크아웃의 `compileall` 및 `pytest -q`를 오프라인으로 확인하며 원격 브랜치 삭제 push는 건너뜁니다.

```sh
# 훅 직접 실행
bash -n .githooks/pre-push && ./.githooks/pre-push

# push 시 자동 실행 활성화 (선택)
git config core.hooksPath .githooks
```
