"""분할에 문제가 겹치지 않는지, 정답이 모든 경우를 직접 센 결과와 같은지 확인한다."""
import json
import re
from fractions import Fraction
from itertools import combinations, permutations, product

from paintune.utils import config, train
from paintune.utils.problem_generator import generate_problems

KOREAN_COUNT = {"두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6}


def ratio(outcomes, event):
    outcomes = list(outcomes)
    return Fraction(sum(1 for o in outcomes if event(o)), len(outcomes))


def tenths(text):
    return int(Fraction(text) * 10)


def union(a, b, c):
    """결과 10개짜리 표본공간에서 |A∩B|=c가 되게 A, B를 놓고 합집합을 센다."""
    first, second = set(range(a)), set(range(a - c, a - c + b))
    assert len(first & second) == c and max(second) < 10
    return Fraction(len(first | second), 10)


def expectation(p1, p2, p3):
    space = [1] * p1 + [2] * p2 + [3] * p3
    assert len(space) == 10
    return Fraction(sum(space), 10)


# 문제 문장에서 숫자를 읽어 전수 계산한다. 생성기의 공식은 쓰지 않는다.
SOLVERS = {
    r"(\d+)개의 공에서 (\d+)개를 꺼내는 조합의 수는\?":
        lambda n, r: len(list(combinations(range(int(n)), int(r)))),
    r"동전을 (\d+)번 던질 때, 앞면이 (\d+)번 나올 확률은\?":
        lambda n, k: ratio(product((0, 1), repeat=int(n)), lambda o: sum(o) == int(k)),
    r"주사위를 두 번 던질 때, 합이 (\d+)[이가] 될 확률은\?":
        lambda s: ratio(product(range(1, 7), repeat=2), lambda o: sum(o) == int(s)),
    r"서로 다른 숫자 카드 (\d+)장 중 (\d+)장을 뽑아 나열할 때, '2'가 반드시 포함되도록 하는 경우의 수는\?":
        lambda n, r: sum(1 for p in permutations(range(1, int(n) + 1), int(r)) if 2 in p),
    r"어떤 반의 학생 (\d+)명 중 (\d+)명을 무작위로 뽑을 때, 특정 학생 A가 포함될 확률은\?":
        lambda n, r: ratio(combinations(range(int(n)), int(r)), lambda o: 0 in o),
    r"(\S+) 개의 동전을 동시에 던질 때, 적어도 한 개가 앞면일 확률은\?":
        lambda n: ratio(product((0, 1), repeat=KOREAN_COUNT[n]), any),
    r"A, B 두 사건이 있을 때, P\(A\)=([\d.]+), P\(B\)=([\d.]+), P\(A∩B\)=([\d.]+)일 때, P\(A∪B\)는\?":
        lambda a, b, c: union(tenths(a), tenths(b), tenths(c)),
    r"확률변수 X가 1,2,3 값을 가질 확률이 각각 ([\d.]+), ([\d.]+), ([\d.]+)일 때, 기댓값 E\(X\)는\?":
        lambda a, b, c: expectation(tenths(a), tenths(b), tenths(c)),
}


def solve(question):
    hits = [(solver, m) for pattern, solver in SOLVERS.items()
            if (m := re.fullmatch(pattern, question))]
    assert len(hits) == 1, f"검산할 수 없는 문제: {question}"
    solver, match = hits[0]
    return Fraction(solver(*match.groups()))


def stored_problems():
    with open(config.DATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def test_all_answers_match_enumeration():
    generated = generate_problems()
    assert len(generated) > 200
    for row in stored_problems() + generated:
        assert Fraction(row["answer"]) == solve(row["question"]), row
        assert row["explanation"].endswith(row["answer"]), row


def test_stored_data_is_unique_and_has_no_source_labels():
    rows = stored_problems()
    assert len({r["question"] for r in rows}) == len(rows)
    assert all(set(r) == {"question", "answer", "explanation"} for r in rows)


def test_train_and_eval_share_no_problem(tmp_path):
    # 같은 문제가 여러 번(공백만 다르게도) 들어 있어도 양쪽에 걸치면 안 된다
    rows = stored_problems()
    noisy = rows * 20 + [{**r, "question": f" {r['question']}  "} for r in rows]
    path = tmp_path / "noisy.json"
    path.write_text(json.dumps(noisy, ensure_ascii=False), encoding="utf-8")

    split = train.load_splits(path)
    train_q = [" ".join(q.split()) for q in split["train"]["question"]]
    eval_q = [" ".join(q.split()) for q in split["test"]["question"]]

    assert eval_q and not set(train_q) & set(eval_q)
    assert len(train_q + eval_q) == len(set(train_q + eval_q))
    assert list(train.load_splits(path)["test"]["question"]) == list(split["test"]["question"])
