"""질문 속 나이 ↔ 설명서 문장 속 나이 조건을 코드로 비교한다 (모델이 놓친 나이 금지·상의 문장을 더하기 위해).

모델(번호 고르기)은 '다섯 살'과 '만 6세 미만의 소아'를 잇는 데 약하고, 나이가 나오면 나이별 용량 문장만 고르는 경향이 있다.
나이 비교는 규칙으로 정확히 할 수 있으므로 코드가 맡는다.

  question_ages(q)      → 질문 속 사람 나이 [(lo, hi)] (개월, hi는 미포함). 나이가 없으면 []
  sentence_ages(text)   → 제한 문장(복용하지 마십시오 / 상의 / 지시 …) 속 '나이 묶음만으로 된 항목'의 범위 [(lo, hi)]
  age_keys(q, units)    → 질문 나이와 겹치는 나이 조건이 있는 문장의 key

나이 묶음은 '만 6세 미만의 소아', '만 3개월 미만의 영아 및 만 2세 미만의 소아', '만 24개월 이상 7세 이하 영·유아'처럼
쉼표로 나뉜 한 항목이 나이와 대상 이름뿐일 때만 쓴다. '수두에 감염된 … 만 15세 미만의 어린이'처럼 다른 조건이 붙으면
나이만으로 해당하는 게 아니므로 쓰지 않는다. 나이별 용량 문장(사용법)은 제한 문장이 아니므로 더하지 않는다.
"""
import re

INF = 10 ** 4

# ── 질문 쪽 ──
_ONES = {"한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "네": 4, "넷": 4, "다섯": 5, "여섯": 6, "일곱": 7,
         "여덟": 8, "아홉": 9}
_TENS = {"열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50, "예순": 60, "일흔": 70, "여든": 80, "아흔": 90}
_KNUM = (r"(?:(?:" + "|".join(_TENS) + r")\s?(?:" + "|".join(sorted(_ONES, key=len, reverse=True)) + r")?|(?:"
         + "|".join(sorted(_ONES, key=len, reverse=True)) + r"))")
NUM = rf"(\d+|{_KNUM})"
PREG = re.compile(r"임신|임산|뱃속|태아|출산\s*예정")


def knum(s):
    s = s.replace(" ", "")
    if s.isdigit():
        return int(s)
    n = 0
    for t, v in _TENS.items():
        if s.startswith(t):
            n, s = v, s[len(t):]
            break
    return n + _ONES.get(s, 0) if s else n


_Q = [  # (패턴, 범위 함수)
    (re.compile(rf"(?<![몇\d]){NUM}\s*살"), lambda n: (n * 12, n * 12 + 12)),
    (re.compile(r"(?<!\d)(\d+)\s*세(?!대|트|요|척|제|탁|면|수|미|균|포)"), lambda n: (n * 12, n * 12 + 12)),
    (re.compile(rf"(?:생후|태어난\s*지)\s*{NUM}\s*(?:개월|달)"), lambda n: (n, n + 1)),
    (re.compile(rf"{NUM}\s*(?:개월|달)\s*(?:된|짜리|아기|애기|아이|애|아들|딸|이에요|인데|이고|차\b|밖에)"),
     lambda n: (n, n + 1)),
    (re.compile(rf"(?:생후|태어난\s*지)\s*{NUM}\s*주"), lambda n: (0, n // 4 + 1)),
    (re.compile(rf"{NUM}\s*주\s*(?:된|짜리)\s*(?:아기|애기|신생아)"), lambda n: (0, n // 4 + 1)),
    (re.compile(r"(두|세|네|다섯)\s*돌"), lambda n: (n * 12, n * 12 + 12)),
    (re.compile(r"초등(?:학교|학생)?\s*" + NUM + r"\s*학년"), lambda n: ((n + 5) * 12, (n + 7) * 12)),
    (re.compile(r"중(?:학교|학생)?\s*" + NUM + r"\s*학년|(?<![가-힣])중([1-3])(?!\d)"), lambda n: ((n + 11) * 12, (n + 13) * 12)),
    (re.compile(r"고(?:등학교|등학생|등)?\s*" + NUM + r"\s*학년|(?<![가-힣])고([1-3])(?!\d)"), lambda n: ((n + 14) * 12, (n + 16) * 12)),
]
_Q_FIXED = [  # (패턴, 범위)
    (re.compile(r"(?<![두세네섯])\s?돌\s*(?:도|이)?\s*(?:안|전|미만|못)"), (0, 12)),
    (re.compile(r"(?<![두세네섯])\s?돌\s*(?:지난|된|쟁이|넘은|막)|(?:^|\s)돌\s*(?:아기|애기|아이)"), (12, 24)),
    (re.compile(r"신생아"), (0, 1)),
    (re.compile(r"초등학생|초등학교\s*(?:다니|에\s*다니)"), (72, 156)),
    (re.compile(r"중학생"), (144, 192)),
    (re.compile(r"고등학생|고딩"), (180, 228)),
    (re.compile(r"유치원"), (36, 84)),
]
_MONTH_PAT = (2, 3, 4, 5)  # _Q에서 개월·달·주 패턴 (임신 질문에서는 쓰지 않음)


def question_ages(q):
    """질문 속 사람 나이 → [(lo, hi)] 개월 범위 (겹치는 것도 그대로). 나이가 없으면 []"""
    out = []
    preg = bool(PREG.search(q))
    taken = []  # 이미 쓴 글자 범위 (예: '두 돌'의 '돌'을 '돌 아기'로 다시 세지 않게)
    for i, (p, f) in enumerate(_Q):
        if preg and i in _MONTH_PAT:
            continue
        for m in p.finditer(q):
            n = knum(next(g for g in m.groups() if g))
            if n <= 0 and i not in _MONTH_PAT:
                continue
            out.append(f(n))
            taken.append(m.span())
    for p, rng in _Q_FIXED:
        for m in p.finditer(q):
            if any(a <= m.start() < b or a < m.end() <= b for a, b in taken):
                continue
            out.append(rng)
    return out


# ── 설명서 쪽 ──
RESTRICT = re.compile(r"마십시오|마세요|상의|지시|금기|투여하지|복용하지|사용하지|중지|주의하")
_LEAD = re.compile(r"^(?:이 약을\s*)?(?:복용|사용|투여|투약)하기\s*전에\s*")
_PRED = re.compile(r"(?:은|는|에게는|에게|에는|의 경우|인 경우)\s+\S.*$")
_RANGE2 = re.compile(r"(?:만\s*)?(\d+)\s*(?:[~∼\-]|에서)\s*(?:만\s*)?(\d+)\s*(세|개월)\s*(미만|이하)?")
_ONE = re.compile(r"(?:만\s*)?(\d+)\s*(세|개월)\s*(이상|초과|미만|이하)?")
_REST = re.compile(r"\(.*?\)|(?:복용|사용|투여)이\s*꼭\s*필요한|꼭\s*필요한(?:\s*경우의)?|만|의|및|또는|소아|영아|유아|영유아|"
                   r"유소아|어린이|젖먹이|아이|아동|신생아|청소년|갓난아기|고령자|노인|환자|미만|이하|이상|초과|에서|[\s,·ㆍ․∙·‧•・~∼\-]")


_DOT = re.compile(r"(영|유)\s*[·ㆍ․∙.·‧•・]\s*(유아|소아)")  # '영·유아', '영.유아', '유·소아' → '영유아', '유소아'


def _split_items(text):
    """쉼표로 항목 나누기 (괄호 안 쉼표는 나누지 않음)"""
    items, depth, cur = [], 0, ""
    for ch in text:
        depth += ch == "("
        depth -= ch == ")" and depth > 0
        if ch in ",;" and depth == 0:
            items.append(cur)
            cur = ""
        else:
            cur += ch
    return items + [cur]


def _months(n, unit):
    return n * 12 if unit == "세" else n


def _bounds(part):
    """'만 7세 이상~만 11세 미만' 같은 나이 묶음 하나 → (lo, hi) 개월"""
    m = _RANGE2.search(part)
    if m:
        a, b, unit, op = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        hi = _months(b, unit) + (1 if unit == "개월" else 12) if op in (None, "이하") else _months(b, unit)
        return _months(a, unit), hi
    lo, hi = 0, INF
    toks = _ONE.findall(part)
    if not toks:
        return None
    for n, unit, op in toks:
        n = int(n)
        v = _months(n, unit)
        step = 1 if unit == "개월" else 12
        if op == "이상":
            lo = v
        elif op == "초과":
            lo = v + step
        elif op == "미만":
            hi = v
        elif op == "이하":
            hi = v + step
        elif len(toks) == 1:  # '3세 어린이' → 그 나이 한 해
            lo, hi = v, v + step
    return (lo, hi) if lo < hi else None


def sentence_ages(text):
    """제한 문장 속 나이 묶음 항목 → [(lo, hi)]. 제한 문장이 아니면 []"""
    if not RESTRICT.search(text):
        return []
    out = []
    for item in _split_items(_LEAD.sub("", text.strip().rstrip("."))):
        item = _PRED.sub("", _DOT.sub(r"\1\2", item.strip()))
        if not _ONE.search(item) or _REST.sub("", _ONE.sub("", _RANGE2.sub("", item))):
            continue  # 나이 말고 다른 조건이 섞인 항목
        for part in re.split(r"\s+(?:및|또는)\s+", item):
            b = _bounds(part)
            if b:
                out.append(b)
    return out


def age_keys(question, units):
    """질문 나이와 겹치는 나이 조건이 있는 제한 문장의 key 목록 (units: [{key, text}], 설명서 문장만)"""
    qa = question_ages(question)
    if not qa:
        return []
    keys = []
    for u in units:
        if u["key"].startswith("DUR:"):
            continue
        if any(lo < chi and clo < hi for lo, hi in qa for clo, chi in sentence_ages(u["text"])):
            keys.append(u["key"])
    return keys
