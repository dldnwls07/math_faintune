"""매개변수로 문제, 정답, 풀이를 함께 계산한다. 문장 형식은 data/의 원본 문제와 같다."""
from fractions import Fraction
from math import comb, factorial

# ponytail: 유형 8개, 두 자리 이하 숫자. 새 유형은 여기에 루프 하나와 tests/test_data.py의 검산식을 추가한다.


def _decimal(tenths):
    return f"{tenths / 10:g}"


def generate_problems():
    problems = []

    def add(question, answer, explanation):
        answer = str(answer)
        problems.append({"question": question, "answer": answer, "explanation": explanation + answer})

    for n in range(4, 13):
        for r in range(2, n - 1):
            add(f"{n}개의 공에서 {r}개를 꺼내는 조합의 수는?", comb(n, r), f"C({n},{r})=")

    for n in range(3, 11):
        for k in range(1, n):
            add(f"동전을 {n}번 던질 때, 앞면이 {k}번 나올 확률은?", Fraction(comb(n, k), 2**n),
                f"B({n},0.5)에서 P(X={k})=C({n},{k})*(1/2)^{n}={comb(n, k)}/{2**n}=")

    for s in range(2, 13):
        particle = "가" if s % 10 in (2, 4, 5, 9) else "이"  # 읽는 숫자에 받침이 없으면 '가'
        count = min(s - 1, 13 - s)
        add(f"주사위를 두 번 던질 때, 합이 {s}{particle} 될 확률은?", Fraction(count, 36),
            f"합이 {s}인 경우 {count}가지, 전체 36가지 → {count}/36=")

    for n in range(4, 10):
        for r in range(2, min(n, 5)):
            others, orders = comb(n - 1, r - 1), factorial(r)
            add(f"서로 다른 숫자 카드 {n}장 중 {r}장을 뽑아 나열할 때, '2'가 반드시 포함되도록 하는 경우의 수는?",
                others * orders,
                f"'2'를 뺀 {n - 1}장에서 {r - 1}장 선택: C({n - 1},{r - 1})={others}, "
                f"{r}장 나열: {r}!={orders} → {others}×{orders}=")

    for n in range(5, 21):
        for r in range(2, 5):
            favorable, total = comb(n - 1, r - 1), comb(n, r)
            add(f"어떤 반의 학생 {n}명 중 {r}명을 무작위로 뽑을 때, 특정 학생 A가 포함될 확률은?",
                Fraction(r, n),
                f"A가 포함된 조합: C({n - 1},{r - 1})={favorable}, 전체 조합: C({n},{r})={total} → "
                f"{favorable}/{total}=")

    for n, word in enumerate(("두", "세", "네", "다섯", "여섯"), start=2):
        add(f"{word} 개의 동전을 동시에 던질 때, 적어도 한 개가 앞면일 확률은?", 1 - Fraction(1, 2**n),
            f"전체 경우의 수 {2**n}, 적어도 앞면 하나: {2**n - 1}가지 → ")

    for a in range(3, 8):
        for b in range(3, 8):
            for c in range(max(1, a + b - 10), min(a, b) + 1):
                pa, pb, pc = _decimal(a), _decimal(b), _decimal(c)
                add(f"A, B 두 사건이 있을 때, P(A)={pa}, P(B)={pb}, P(A∩B)={pc}일 때, P(A∪B)는?",
                    _decimal(a + b - c),
                    f"P(A∪B)=P(A)+P(B)-P(A∩B)={pa}+{pb}-{pc}=")

    for p1 in range(1, 9):
        for p2 in range(1, 10 - p1):
            p3 = 10 - p1 - p2
            q1, q2, q3 = _decimal(p1), _decimal(p2), _decimal(p3)
            add(f"확률변수 X가 1,2,3 값을 가질 확률이 각각 {q1}, {q2}, {q3}일 때, 기댓값 E(X)는?",
                _decimal(p1 + 2 * p2 + 3 * p3),
                f"E(X)=1×{q1} + 2×{q2} + 3×{q3} = ")

    return problems
