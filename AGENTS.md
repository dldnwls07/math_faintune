# math_faintune

한국어 확률·통계 문제를 `google/mt5-base` + LoRA로 학습해 풀게 하려는 Python 프로젝트입니다. 학습 결과와 성능 수치는 저장소에 없습니다.
이름이 섞여 있습니다: 저장소 `math_faintune`, 배포 이름 `math-faintune`, 패키지 `paintune`.

## 구조와 의존 방향

| 경로 | 역할 | 프로젝트 내부 import |
|---|---|---|
| `paintune/utils/prompting.py` | 공용 입력 프롬프트·타깃 규칙 (표준 라이브러리만) | 없음 |
| `paintune/utils/problem_generator.py` | 매개변수로 문제·정답·풀이 생성 (표준 라이브러리만) | 없음 |
| `paintune/utils/custom_metrics.py` | 안전한 정답 추출·유리수 정규화·정확도 (표준 라이브러리만) | 없음 |
| `paintune/utils/config.py` | 모델 이름(`google/mt5-base`), 경로, 학습 값, API 설정 | 없음 |
| `paintune/utils/preprocess.py` | 토크나이저 로드, `-100` 라벨 마스킹, 실제 `explanation` 반영, 디코딩 | config, prompting |
| `paintune/utils/train.py` | 진입점: 데이터 병합·중복 제거·분할, `Seq2SeqTrainer` LoRA 학습 | config, custom_metrics, preprocess, problem_generator |
| `paintune/utils/infer.py` | 진입점: 전체 모델/어댑터 로드, `predict()`, 지연 로딩 `MathSolver` | config, preprocess, prompting |
| `paintune/utils/app.py` | 진입점: FastAPI `POST /math-solver` 서버 (기본 `127.0.0.1:8000`) | config, infer |
| `paintune/data/hakttong_dataset_fixed.json` | 원본 문제 8개 | - |
| `tests/test_data.py` | 정답 전수 검산, 중복·출처 차단, 분할 검증 | config, train, problem_generator |
| `tests/test_train.py` | CPU/mT5 정밀도 인자, T5/mT5 LoRA·평가 연결, 오류 종료 | config, train |
| `tests/test_preprocess.py` | `-100` 마스킹, 실제 `explanation`, 프롬프트 단일화, 계층 경계 | config, infer, preprocess, prompting |
| `tests/test_metrics.py` | 수치·분수 동등성, 0 나눗셈/비유한 방어, `compute_metrics` | custom_metrics, train |
| `tests/test_api.py` | FastAPI `TestClient`, 어댑터 로드, 지연 로딩, 기본 호스트 | app, config, infer, prompting |

## 설치·실행·테스트

Python 3.11 이상. 버전은 `pyproject.toml`에 고정돼 있습니다.

확인한 명령 (macOS, uv, Python 3.12):

```sh
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -e '.[test]'      # API 의존성(math-faintune[api]) 포함
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q      # 54개, 모델 다운로드 없음
HF_HUB_OFFLINE=1 .venv/bin/python -m compileall -q paintune tests
bash -n .githooks/pre-push && ./.githooks/pre-push  # 로컬 검사 훅
graphify update .                                   # 지식그래프, API 키 불필요
```

모델 로드 직전·오프라인 모킹까지만 확인한 명령 (실제 실행 시 가중치를 내려받습니다):

```sh
.venv/bin/python -m paintune.utils.train   # 학습. 결과는 현재 폴더의 results_math_specialized/
.venv/bin/python -m paintune.utils.infer   # 학습 결과가 있어야 함
.venv/bin/python -m paintune.utils.app     # FastAPI 서버. 기본 127.0.0.1:8000
```

린트·포맷·타입 검사 설정과 배포 설정은 없습니다. 선택적으로 `git config core.hooksPath .githooks`로 push 전 검사를 활성화할 수 있습니다.

## 도메인 규칙

- 데이터 한 행은 `question`, `answer`, `explanation`만 가집니다. 근거 없는 연도·시험명·문항 번호 같은 출처를 붙이지 않습니다 (원본 JSON은 테스트가 막음).
- `answer`는 `Fraction`으로 읽히는 문자열이고(`"5/16"`, `"0.7"`), `explanation`은 그 정답으로 끝납니다.
- 생성 문제의 문장 형식은 원본 8문제와 같게 둡니다. 새 유형은 `generate_problems()`에 루프를, `tests/test_data.py`의 `SOLVERS`에 전수 계산식을 함께 추가합니다. 검산식은 생성기의 공식을 쓰지 않습니다.
- 학습/평가 분할은 공백을 정규화한 질문으로 중복을 없앤 뒤 합니다 (seed 42, 현재 270/31).
- 평가 문제는 학습 문제와 유형이 같고 숫자만 다릅니다. `eval_loss`나 `eval_math_accuracy`를 일반화 성능으로 보고하지 않습니다.

## 건드리면 안 되는 것

- `pyproject.toml`의 핵심 버전 고정. 바꾸면 `TrainingArguments`·`Trainer` 인자가 깨질 수 있으니 테스트와 함께 별도 작업으로 다룹니다.
- `results_math_specialized/`, 로그, `.env`, `.history/` 등은 커밋하지 않습니다 (`.gitignore`로 무시하며, `.githooks/pre-push` 활성화 시 `.github/workflows/`와 추적 중인 `.history/` 파일도 차단합니다).

## 알려진 문제 및 미확인 항목

- 실제 `google/mt5-base` 토크나이저의 한국어 왕복 변환 및 토큰 길이 제한(`256`/`128`)은 오프라인 환경에서 미확인입니다.
- 실제 GPU 재학습, 성능 수치, CUDA 정밀도(BF16/FP32) 동작은 미확인입니다.
- 원본 데이터 8건의 출처와 사용 권한 근거가 저장소에 없습니다.
- 평가 세트가 동일 유형의 숫자 변형이므로 일반화 성능을 측정할 수 없습니다.

## 작업 규칙

1. 구현, 개선, 수정 등 작업 진행은 로컬과 원격에 브랜치/워크트리(반드시 프로젝트 폴더 `.worktrees` 밑에 만들 것) 개설 후 진행.
2. 모든 코드는 '클린아키텍처'와 'SOLID' 원칙을 절대 준수할 것. (아키텍처는 일류적 구성이어야 함.)
3. 설계상 필요한(타당한) 경우를 제외하고 중복구현을 절대 금지함.
4. advisor 및 code-review를 적극 활용해 2번 원칙과 코드 품질을 유지할 것. 리뷰는 변경 전체를 한 번에 하고, 지적 사항을 모두 고친 뒤 고친 부분만 다시 확인할 것. (600줄이 넘어가는 파일은 미준수 의심해볼 것.)
5. 작업 범위를 축소하거나 미루지 말 것. 발견한 결함은 모두 근본 수정. 새 기능은 추가하지 말고 보고.
6. 규칙은 메모리가 아닌 구조(테스트·훅·검사)로 강제할 것.
7. 해당 브랜치를 각 단계별로 커밋(커밋은 항상 원격도 함께)/푸시. (원격 레포가 없는 경우 private 레포 생성)
8. 끝나면, 전체 CI를 통과시킨 뒤 PR로 묶어 메인으로 머지 후 배포·검증. (배포 설정이 되어 있지 않으면 무시) 테스트 합격 여부를 시간·속도나 재실행에 기대지 말 것.
9. 마무리로 해당 브랜치와 워크트리를 로컬·원격 모두 제거(로컬 브랜치 폴더 포함). graphify 지식그래프 갱신.
10. 작업은 의존관계를 파악해 워크플로우 및 다중 에이전트를 활용할 것. (의미없는 대기 시간 최소화)
11. 스킬을 적절하게 활용할 것. (필수: graphify[`graphify-out`은 `.gitignore`에 추가] / 선택: hallmark, Impeccable, unslop, cloudflare/security-audit-skill)
12. 깃허브 CI 사용 금지. (배포를 위한 Caddy 정도만 허용)
13. Paseo Advisor(/paseo-advisor, [Advisor])는 사용자가 별도로 지정하지 않으면 Advisor(Claude)를 우선 사용한다. Claude 사용 불가·한도 초과·서비스 오류일 때만 동일한 요청으로 Advisor Fallback(GPT)을 한 번 호출하고 전환 사실을 알린다. 거절·취소·권한 대기 시에는 전환하지 않는다.

## 이 프로젝트에 적용할 때

- **1**: 워크트리는 `.worktrees/<이름>`. 새 워크트리에는 `.venv`가 없으므로 위 설치 명령부터 실행합니다.
- **2**: 도메인은 `problem_generator.py`·`prompting.py`·`custom_metrics.py`(표준 라이브러리 전용), 어댑터는 `config.py`·`preprocess.py`, 진입점은 `train.py`·`infer.py`·`app.py`입니다. 도메인/`app.py`의 금지 import와 `paintune/` 내 600줄 제한은 `tests/test_preprocess.py`가 AST로 강제합니다.
- **3**: 프롬프트·타깃 생성은 `prompting.py` 하나로 통합돼 있습니다.
- **4**: 600줄이 넘는 파일은 없습니다.
- **6**: `pytest`(데이터·전처리·계층 경계·지표·배선·API)와 `.githooks/pre-push`(활성화 시 `.github/workflows/` 부재, `.history/` 추적 0건, `compileall`, `pytest -q`)가 규칙을 강제합니다.
- **7**: 원격은 이미 있습니다 (`origin`, 공개 저장소). 로컬 경로와 비밀값을 커밋하지 않습니다.
- **8**: "전체 CI"는 `.githooks/pre-push`와 동일한 오프라인 `compileall` 및 `pytest -q`입니다. 배포 설정이 없으니 배포 단계는 건너뜁니다.
- **9**: 병합 후 메인 체크아웃에서 `graphify update .`를 실행합니다.
- **11**: 화면이 없으므로 hallmark, Impeccable, unslop은 해당 없습니다. `app.py`를 외부에 여는 작업이면 security-audit-skill이 맞습니다.
- **12**: `.github/` 워크플로는 없습니다. 만들지 않고 `.githooks/pre-push`로 차단합니다.
