# math_faintune

한국어 확률·통계 문제를 `google/flan-t5-base` + LoRA로 학습해 풀게 하려는 Python 프로젝트입니다. 학습 결과와 성능 수치는 저장소에 없습니다.
이름이 섞여 있습니다: 저장소 `math_faintune`, 배포 이름 `math-faintune`, 패키지 `paintune`.

## 구조와 의존 방향

| 경로 | 역할 | 프로젝트 내부 import |
|---|---|---|
| `paintune/utils/config.py` | 모델 이름, 데이터·출력 경로, 학습 값 | 없음 |
| `paintune/utils/problem_generator.py` | 매개변수로 문제·정답·풀이 생성 (표준 라이브러리만) | 없음 |
| `paintune/utils/preprocess.py` | 토크나이저 로드, 프롬프트·라벨 만들기 | 없음 |
| `paintune/utils/train.py` | 진입점: 데이터 병합·중복 제거·분할, LoRA 학습 | config, preprocess, problem_generator |
| `paintune/utils/infer.py` | 진입점: 학습 결과로 한 문제 추론 | config, preprocess |
| `paintune/utils/app.py` | FastAPI/LangServe API (현재 실행 안 됨) | 없음 |
| `paintune/utils/custom_metrics.py` | 정답 추출·정규화·정확도 (어디에도 연결 안 됨) | 없음 |
| `paintune/data/hakttong_dataset_fixed.json` | 원본 문제 8개 | - |
| `tests/test_data.py`, `tests/test_train.py` | 정답 전수 검산, 분할, 학습 배선 | config, train, problem_generator |

## 설치·실행·테스트

Python 3.11 이상. 버전은 `pyproject.toml`에 고정돼 있습니다.

확인한 명령 (macOS, uv, Python 3.12):

```sh
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -e '.[test]'
.venv/bin/python -m pytest -q                      # 6개, 모델 다운로드 없음
.venv/bin/python -m compileall -q paintune tests   # 문법 검사
graphify update .                                  # 지식그래프, API 키 불필요
```

모델 로드 직전까지만 확인한 명령 (오프라인에서 `OSError`까지. 실행하면 `google/flan-t5-base`를 내려받습니다):

```sh
.venv/bin/python -m paintune.utils.train   # 학습. 결과는 현재 폴더의 results_math_specialized/
.venv/bin/python -m paintune.utils.infer   # 학습 결과가 있어야 함. -m 없이는 상대 import 때문에 실행 안 됨
```

실행할 수 없는 것: `paintune/utils/app.py` (`fastapi`, `langserve` 등이 의존성에 없음).
린트·포맷·타입 검사 설정은 없습니다. 배포 설정도 없습니다.

## 도메인 규칙

- 데이터 한 행은 `question`, `answer`, `explanation`만 가집니다. 근거 없는 연도·시험명·문항 번호 같은 출처를 붙이지 않습니다 (원본 JSON은 테스트가 막음).
- `answer`는 `Fraction`으로 읽히는 문자열이고(`"5/16"`, `"0.7"`), `explanation`은 그 정답으로 끝납니다.
- 생성 문제의 문장 형식은 원본 8문제와 같게 둡니다. 새 유형은 `generate_problems()`에 루프를, `tests/test_data.py`의 `SOLVERS`에 전수 계산식을 함께 추가합니다. 검산식은 생성기의 공식을 쓰지 않습니다.
- 학습/평가 분할은 공백을 정규화한 질문으로 중복을 없앤 뒤 합니다 (seed 42, 현재 270/31).
- 평가 문제는 학습 문제와 유형이 같고 숫자만 다릅니다. `eval_loss`를 일반화 성능으로 보고하지 않습니다.

## 건드리면 안 되는 것

- `pyproject.toml`의 버전 고정. 바꾸면 `TrainingArguments`·`Trainer` 인자가 깨질 수 있으니 테스트와 함께 별도 작업으로 다룹니다.
- `results_math_specialized/` 등 학습 결과는 커밋하지 않습니다 (`.gitignore`에 없으니 주의).
- `.history/`는 편집기 백업입니다. 현재 코드의 근거로 삼거나 고치지 않습니다.

## 알려진 문제

- flan-t5의 토크나이저는 한국어를 표현하지 못한다는 공개 자료가 있습니다. 로컬에서 재현하지는 않았습니다.
- `app.py`: 고정된 transformers 5.x에 `text2text-generation` 파이프라인이 없고, `RunnablePassthrough(func)`는 입력을 그대로 돌려줍니다. 인증·길이 제한 없이 `0.0.0.0`에 바인딩합니다.
- 프롬프트가 `preprocess.py`, `app.py`, `infer.py`에서 서로 다릅니다.
- `preprocess.py`: 라벨 패딩이 `-100`이 아니라 손실에 포함됩니다. 정답 앞에 고정 문구를 붙이고 `explanation`은 쓰지 않습니다.
- `custom_metrics.py`: `1/0`에서 `ZeroDivisionError`, `10`과 `10.0`을 다른 답으로 봅니다.
- `train.py`는 `학습 가능한 파라미터: None`을 출력합니다.
- `.history/` 파일 26개가 추적 중이고, README는 제목 한 줄입니다.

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
- **2**: 계층 폴더는 없고 모두 `paintune/utils/`에 있습니다. 도메인은 `problem_generator.py`(와 `custom_metrics.py`의 채점), 어댑터는 `preprocess.py`·`config.py`, 진입점은 `train.py`·`infer.py`·`app.py`입니다. 도메인은 transformers·torch·FastAPI를 import하지 않고, 의존은 진입점에서 안쪽으로만 향합니다. `preprocess.py`에는 프롬프트 규칙과 토크나이저 호출이 섞여 있습니다.
- **3**: 프롬프트 세 곳의 중복이 현재 위반입니다. 프롬프트를 고칠 때는 함수 하나로 합칩니다. `.history/`의 코드 사본도 중복입니다.
- **4**: 600줄이 넘는 파일은 없습니다.
- **6**: 있는 검사는 `pytest`(데이터 형식·정답·분할·학습 배선)뿐이고 자동으로 실행되지 않습니다. git 훅, 린트 설정, 계층 의존 검사, 커밋 대상 검사는 아직 없습니다.
- **7**: 원격은 이미 있습니다 (`origin`, 공개 저장소). 로컬 경로와 비밀값을 커밋하지 않습니다.
- **8**: "전체 CI"는 `pytest -q`와 `compileall`입니다. 배포 설정이 없으니 배포 단계는 건너뜁니다.
- **9**: 병합 후 메인 체크아웃에서 `graphify update .`를 실행합니다. `.history/` 사본도 그래프에 들어가니 결과를 볼 때 제외합니다.
- **11**: 화면이 없으므로 hallmark, Impeccable, unslop은 해당 없습니다. `app.py`를 외부에 여는 작업이면 security-audit-skill이 맞습니다.
- **12**: `.github/` 워크플로는 없습니다. 만들지 않습니다.
