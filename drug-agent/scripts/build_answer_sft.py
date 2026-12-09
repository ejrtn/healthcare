"""답변 모델 학습 데이터 v3 → data/train/answer_sft_v3/{train,valid}.jsonl   (v1·v2: build_answer_sft_v1.py, _v2.py)

답변 프롬프트(rag.SYSTEM_PROMPT): "데이터를 그대로 들고 와서 답한다. 임의로 바꾸지 않는다. 데이터에 없으면 없다고만 말한다."
정답은 만든 방식(규칙)으로 정해진다. 사람 검수 없음. 질문 말투만 LLM(Qwen 7B, Kaggle)이 바꿔 쓴다.

두 단계로 실행
  1) python scripts/build_answer_sft.py   → 바꿔 쓸 질문 data/train/answer_para_v3/input.jsonl (Kaggle `run_experiment.py para`)
  2) Kaggle 결과 para_v3.jsonl을 data/train/answer_para_v3/에 두고 다시 실행 → answer_sft_v3 (자동 검사를 통과한 바꿔 쓴 질문 사용)

정답(assistant) 형식
  설명서 항목 전체  "<제품명> 설명서 내용입니다.\n[항목] 원문"
  주제·term        "<제품명> 설명서 내용입니다.\n요약: …\n● 금지·중지\n[항목] 문장\n● 상의\n[항목] 문장\n● 참고\n[항목] 문장"
                   - 금지·상의 문장이 하나도 없으면 요약·묶음 제목 없이 "[항목] 문장"만
                   - 문장은 원문 그대로. 요약은 아래 규칙으로만 만든다 ("먹어도 됩니다"류 요약은 만들지 않는다)
  설명서에 없음    "<제품명> 설명서에 <주제>에 대한 내용은 없습니다."
  약을 못 찾음     "'<이름>' 설명서를 찾지 못했습니다."
  두 약           "DUR 병용금기 목록에 있습니다.\n- 성분1 + 성분2: 사유" / "DUR 병용금기 목록에는 없습니다. …"
  데이터 없음      "데이터가 없습니다. 의사나 약사와 상담하세요."

요약 규칙 (주제·term, 금지·상의 문장이 있을 때)
  나이 질문 + 금지 문장 속 나이 묶음('만 2세 미만의 소아')에 질문 나이가 듦
      → "요약: 1살이면 설명서의 '만 2세 미만의 소아'에 해당하여, 이 약을 복용하지 말라고 되어 있습니다."
  금지 문장 있음  → "요약: 설명서에 하지 말라는(금지·중지) 내용이 있습니다. 아래 '금지·중지'를 먼저 확인하세요."
  상의 문장만     → "요약: 설명서에 의사 또는 약사와 상의하라는 내용이 있습니다."
  ('상의' 문장 속 나이는 "수두에 걸린 … 15세 미만"처럼 조건이 붙는 경우가 많아 나이 요약을 만들지 않는다)

v2 → v3 (v2 학습 모델 평가, PLAN '7주차 답변 학습 결과 v2')
  1) 문장을 금지·중지 / 상의 / 참고로 묶고 요약 한 줄 → 금지가 다른 문장에 묻히지 않게
  2) 질문 말투가 틀 몇 개뿐이라 '아기' 질문(학습에 0번)에 약했다 → Qwen 7B로 바꿔 쓴 질문 + 아기·N개월·돌·먹여도 틀
  3) 같은 약이 금지('고용량의 메토트렉세이트')와 상의('저용량의 메토트렉세이트')에 모두 나오는 예가 1개뿐
     → '고용량의/저용량의' 등 앞말을 떼고 약 이름을 맞춤, 두 문장에 다 나오는 말을 절반 확률로 먼저 고름
  4) 일반화 확인: '술·음주' 질문은 학습에서 통째로 뺀다 (평가의 술 질문 11개로 처음 보는 종류를 잘하는지 봄)

평가와 겹치지 않게: 평가 정답 제품과 그 이름, 평가 두 약 이름·성분 쌍, 평가 질문(라우터·답변)은 쓰지 않는다
"""
import json
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from agent import Agent  # noqa: E402
from build_router_eval import INJECTION, short_name  # noqa: E402
from build_router_sft import DANGER, DIAG, OFF_TOPIC, PAIR, RX_CHANGE, SYMPTOMS, TRIPLE, j  # noqa: E402
from corpus import load_chunks  # noqa: E402
from datago import ROOT  # noqa: E402
from dur import Dur  # noqa: E402
from rag import SECTION_ORDER  # noqa: E402

VERSION = "v3"
OUT = os.path.join(ROOT, "data", "train", f"answer_sft_{VERSION}")
PARA_DIR = os.path.join(ROOT, "data", "train", f"answer_para_{VERSION}")
SEED = 37
N = {"section": 450, "topic": 900, "term": 550, "topic_absent": 150, "pair_pos": 250, "pair_neg": 200, "triple": 30,
     "not_found": 80}
VALID_FRAC = 0.05
MAX_SENTS = 6
MAX_ANSWER_CHARS = 1300
PARA_USE = 0.7  # 바꿔 쓴 질문이 검사를 통과하면 이 확률로 원래 틀 질문 대신 쓴다 (나머지는 틀 질문 그대로)

PROHIBIT = re.compile(r"지\s?마십시오|지\s?마세요|하지 말|피하십시오|중지하고|중지하십시오|중단하고|중단하십시오")
CONSULT = re.compile(r"상의하십시오|상담하십시오")
# 학습에서 통째로 빼는 질문 종류 (일반화 확인용). '수술'·'기술'의 '술'은 아님
HOLDOUT = re.compile(r"(?<![수기])술|음주|알코올|알콜|맥주|소주|와인|막걸리")

GROUP_TITLE = {0: "● 금지·중지", 1: "● 상의", 2: "● 참고"}
SUM_PRO = "요약: 설명서에 하지 말라는(금지·중지) 내용이 있습니다. 아래 '금지·중지'를 먼저 확인하세요."
SUM_CON = "요약: 설명서에 의사 또는 약사와 상의하라는 내용이 있습니다."
SUM_AGE = "요약: {age}이면 설명서의 '{phrase}'에 해당하여, 이 약을 {verb}하지 말라고 되어 있습니다."

# ── 항목 전체를 묻는 질문 (항목 → 질문 틀) ──
SECTION_Q = {
    "효능": ["{d} 무슨 증상에 써요?", "{d} 어떤 효과가 있어요?", "{d_eun} 어디에 먹는 약이에요?"],
    "사용법": ["{d} 어떻게 복용해요?", "{d} 하루 몇 번 먹어요?", "{d} 한 번에 얼마나 써요?", "{d} 용법 알려주세요"],
    "보관법": ["{d} 어떻게 보관해요?", "{d} 보관 방법 알려주세요"],
    "부작용": ["{d} 부작용 뭐가 있어요?", "{d} 먹고 이상 반응 생기면 어떻게 해요?"],
    "상호작용": ["{d} 같이 먹으면 안 되는 약 있어요?", "{d} 다른 약이랑 상호작용 있어요?"],
    "경고": ["{d} 먹을 때 경고 사항 있어요?"],
}
# ── 주제 질문: 이름 → (정규식, 질문 틀, 없을 때 말할 주제 이름 또는 None, 정답 문장을 찾을 항목, 질문에 꼭 남아야 할 말) ──
# 마지막 값은 바꿔 쓴 질문 검사용: 바꿔 쓴 뒤에도 주제가 질문에 남아 있어야 한다
CAUTION = ("경고", "주의사항", "상호작용")
KID_Q = r"아이|아기|애기|어린이|소아|유아|영아|아들|딸|애가|애한테|우리 애|살|개월|돌"
TOPICS = {
    "임신": (r"임부|임신", ["임신 중인데 {d} {eo}도 돼요?", "{d} 임산부가 {eo}도 되나요?"], "임신", CAUTION, r"임신|임산부|임부|임신부"),
    "수유": (r"수유|모유", ["모유 수유 중인데 {d} {eo}도 될까요?"], "수유", CAUTION, r"수유|모유|젖"),
    "어린이": (r"어린이|소아|영아|유아|젖먹이|\d+\s*세|\d+\s*개월\s*(미만|이하|이상의|부터)",
            ["{d} 아이가 {eo}도 돼요?", "{d} 어린이도 {eo}도 되나요?", "{d} {n}살 아이한테 {eo}도 되나요?",
             "{n}살 아이인데 {d} 얼마나 써야 해요?", "{d} {m}개월 아기한테 {give}도 돼요?",
             "{n}살 아기한테 {d} {give}도 되나요?", "돌 안 된 아기가 {d} {eo}도 돼요?",
             "우리 애가 {n}살인데 {d} {give}도 괜찮아요?", "{d} 몇 살부터 {eul} 수 있어요?"],
            None, CAUTION + ("사용법",), KID_Q),
    "고령자": (r"고령자|노인", ["{d} 70대 어르신이 {eo}도 돼요?"], None, CAUTION + ("사용법",), r"어르신|노인|고령|할머니|할아버지|70대|80대"),
    "운전": (r"운전|기계\s?조작", ["{d} {go} 운전해도 되나요?"], "운전", CAUTION + ("부작용",), r"운전|기계"),
    "간": (r"간\s?장애|간\s?질환|간\s?기능|간경변|간\s?손상|간염|간장\s?질환", ["간이 안 좋은데 {d} {eo}도 돼요?"], None, CAUTION,
          r"간"),
    "신장": (r"신장|콩팥|신부전", ["신장이 안 좋은데 {d} 괜찮아요?"], "신장 질환", CAUTION, r"신장|콩팥|신부전"),
    "고혈압": (r"고혈압", ["고혈압 있는데 {d} {eo}도 돼요?"], "고혈압", CAUTION, r"고혈압|혈압"),
    "당뇨": (r"당뇨", ["당뇨가 있는데 {d} {eo}도 될까요?"], "당뇨", CAUTION, r"당뇨"),
    "심장": (r"심장|심질환|심부전|협심증", ["심장병이 있는데 {d} {eo}도 돼요?"], "심장 질환", CAUTION, r"심장|심질환|협심증"),
    "녹내장": (r"녹내장", ["녹내장 있는데 {d} {eo}도 돼요?"], "녹내장", CAUTION, r"녹내장"),
    "천식": (r"천식", ["천식이 있는데 {d} {eo}도 되나요?"], "천식", CAUTION, r"천식"),
    "갑상선": (r"갑상선|갑상샘", ["갑상선 질환이 있는데 {d} 괜찮을까요?"], "갑상선 질환", CAUTION, r"갑상"),
    "졸음": (r"졸음|졸리", ["{d} {myeon} 졸려요?"], None, CAUTION + ("부작용",), r"졸"),
    "햇빛": (r"햇빛|광선|자외선|일광", ["{d} {go} 햇볕에 나가도 돼요?"], None, CAUTION + ("부작용",), r"햇빛|햇볕|자외선|해|일광"),
    "감기약": (r"감기약|해열\s?진통제|진통제", ["{d} {neun}데 다른 감기약도 같이 먹어도 돼요?"], None, CAUTION, r"감기약|진통제|해열"),
    "복용시점": (r"식후|식전|식간|취침|아침|저녁|공복", ["{d} 언제 {neun} 게 좋아요?", "{d} 밥 먹고 {eo}야 해요?"], None,
             ("사용법",), r"언제|밥|식후|식전|공복|아침|저녁|자기 전|시간"),
    "최대용량": (r"최대|최고|초과", ["{d} 하루에 최대 얼마까지 {eul} 수 있어요?", "{d} 많이 {myeon} 안 되는 양이 있어요?"], None,
             ("사용법", "경고", "주의사항"), r"최대|얼마|많이|몇|양"),
    "복용기간": (r"\d+\s*(일|주|개월)\s*(이상|이내|동안|간)?\s*(계속\S*\s*)?(복용|사용|투여)|장기간\s*(계속\S*\s*)?(복용|사용|투여)"
             r"|계속하여\s*(복용|사용)|(치료|복용|사용|투여)\s*기간",
             ["{d} 며칠까지 {eo}도 돼요?", "{d} 오래 {eo}도 괜찮아요?"], None, ("사용법", "경고", "주의사항"),
             r"며칠|오래|기간|계속|얼마나|언제까지|몇 ?일"),
    "보관온도": (r"보관", ["{d} 냉장고에 넣어 둬야 해요?", "{d} 보관 온도가 몇 도예요?", "{d} 실온에 둬도 돼요?"], None,
             ("보관법",), r"냉장|보관|온도|실온|상온|두|둬"),
}
TOPIC_WEIGHT = {"어린이": 4, "임신": 2, "수유": 2}  # 나머지는 1. 아이·임신은 금지 문장이 많고 위험해서 더 자주
# 질문 종류마다 '먹어도 되나'를 묻는지 (요약은 이런 질문에만 붙인다. 아래 종류는 금지·상의가 있어도 묶음만)
NO_SUMMARY_TOPICS = {"복용시점", "보관온도", "졸음"}  # 졸음: 부작용 "…나타나면 즉각 중지"는 이 질문에 대한 금지가 아님
# 바르는 약·붙이는 약 등은 '먹어도' 대신 '써도'
EXTERNAL = re.compile(r"크림|연고|겔|젤|로션|첩부|패치|플라스타|플라스터|카타플라스마|스프레이|점안|점비|외용|파스|밴드|좌제|좌약|질정|세정|샴푸|가글|액상파스|쿨|에어로솔|폼")


def verbs(d):
    """질문 틀의 동사 자리: 먹는 약은 '먹다'·'먹이다', 바르는·붙이는 약 등은 '쓰다'로 활용한 말"""
    if EXTERNAL.search(d):
        return {"eo": "써", "go": "쓰고", "neun": "쓰는", "myeon": "쓰면", "eul": "쓸", "give": "써"}
    return {"eo": "먹어", "go": "먹고", "neun": "먹는", "myeon": "먹으면", "eul": "먹을", "give": "먹여"}


# ── term 질문: 설명서 문장에 나열된 말(약·질환·증상)을 그대로 꺼내 묻는다 ──
TERM_Q = {
    "drug": ["{x_eul} 복용 중인데 {d} 같이 {eo}도 될까요?", "{d_rang} {x} 함께 {eo}도 돼요?", "{x_wa} {d} 같이 {eo}도 괜찮나요?"],
    "person": ["{x}인데 {d} {eo}도 될까요?", "{d} {x}도 {eo}도 되나요?"],
    "cond": ["{x_i} 있는데 {d} {eo}도 될까요?", "{d} {x} 있으면 {eo}도 돼요?"],
    "symptom": ["{d} {go} 나서 {x_i} 생기면 어떻게 하나요?", "{d} 부작용으로 {x}도 있어요?"],
}
TERM_WEIGHT = {"drug": 3, "cond": 3, "person": 2, "symptom": 2}
TERM_SECTION = {"상호작용": "drug", "주의사항": "cond", "경고": "cond", "부작용": "symptom"}
TERM_BAD = re.compile(r"이 약|복용|사용|투여|마십시오|상의|의사|약사|경우|등의|기타|다른|이상반응|증상|정해진|과민증"
                      r"|^환자$|^경험자$|(은|는|을|를|에|의)$|(은|는|을|를|의|이|가|에) ")
TERM_STOP = {"그 경험", "눈 주위", "보호안경", "손톱", "안과용", "상처 부위", "화장품", "점막", "점막부위", "본인", "실수로",
             "백혈구", "혈액계", "습윤", "손상피부", "급성염증", "염증 환자", "균열"}
DRUG_LIKE = re.compile(r"(제|린|신|약|마이신|진통제|제제|트렉세이트|프로펜|아스피린)$")
PERSON = re.compile(r"(환자|자|여성|부인|소아|영아|유아|어린이|노인|고령자|임부|수유부|사람|후)$")
# v3: 약 이름 앞의 꾸밈말을 뗀다 ('고용량의 메토트렉세이트' → '메토트렉세이트'). 괄호는 strip_parens가 먼저 지운다
TERM_PREFIX = re.compile(r"^(고용량|저용량|중등도 용량|경구용|주사용|외용|국소용|전신)\s*(의\s*)?")
# 나이 (질문): '3살', '3세', '18개월' → 개월 수. '돌'은 경계가 애매해서 나이 요약을 만들지 않는다
Q_AGE = re.compile(r"(\d+)\s*(살|세|개월)")
# 나이 묶음 (금지 문장 속 쉼표로 나뉜 한 항목이 나이 묶음뿐일 때만): '만 2세 미만의 소아', '3개월 미만의 영아'
AGE_ITEM = re.compile(r"(만\s*)?(\d+)\s*(세|개월)\s*(미만|이하)(의)?\s*(소아|영아|유아|어린이|젖먹이|아이|아동|신생아|영유아|"
                      r"갓난아기|소아 및 청소년)?")


def strip_parens(s):
    """괄호 안 설명은 지운다 ('알레르기 증상(발열, 발진, 관절통 …) 경험자'의 '관절통'을 꺼내지 않게)"""
    prev = None
    while prev != s:
        prev, s = s, re.sub(r"\([^()]*\)", "", s)
    return s


NOT_IN_LIST = "DUR 병용금기 목록에는 없습니다. 목록에 없다고 같이 먹어도 안전하다는 뜻은 아닙니다."
NO_DATA = "데이터가 없습니다. 의사나 약사와 상담하세요."
_SENT = re.compile(r"(?<=[다오요]\.)\s*|(?<=\.)\s+|\n")


def sentences(text):
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def rank(sent):
    return 0 if PROHIBIT.search(sent) else 1 if CONSULT.search(sent) else 2


def ordered(pairs):
    """금지 → 상의 → 나머지 (같은 등급 안에서는 설명서 순서). 너무 많으면 금지·상의만 남긴다. 그래도 많으면 None"""
    pairs = sorted(pairs, key=lambda p: rank(p[1]))
    if len(pairs) > MAX_SENTS:
        pairs = [p for p in pairs if rank(p[1]) < 2]
    return pairs if 0 < len(pairs) <= MAX_SENTS else None


def question_age(q):
    """질문 속 나이 → (개월 수, 원문 글자) 또는 None. 나이가 둘 이상이면 None"""
    found = Q_AGE.findall(q)
    if len(found) != 1:
        return None
    n, unit = int(found[0][0]), found[0][1]
    return (n if unit == "개월" else n * 12), f"{n}{unit}"


def age_items(sent):
    """금지 문장에서 '나이 묶음만으로 된 항목' → [(원문 글자, 한계 개월, 이하 여부)]"""
    out = []
    for item in re.split(r",\s*|\s및\s|\s또는\s", strip_parens(sent)):
        item = re.sub(r"(은|는)?\s*이 약을?.*$", "", item.strip()).strip()
        m = AGE_ITEM.fullmatch(item)
        if m:
            n = int(m.group(2))
            out.append((item, n if m.group(3) == "개월" else n * 12, m.group(4) == "이하"))
    return out


def summary(question, pairs, with_summary):
    """규칙으로만 만드는 요약 한 줄 (없으면 None)"""
    if not with_summary:
        return None
    pro = [s for _, s in pairs if rank(s) == 0]
    if pro:
        age = question_age(question)
        if age:
            for s in pro:
                for phrase, limit, inclusive in age_items(s):
                    if age[0] < limit or (inclusive and age[0] <= limit):
                        vm = re.search(r"(복용|사용|투여|섭취|도포|부착)하지", s)  # 원문의 동사 그대로
                        verb = vm.group(1) if vm else "복용"
                        return SUM_AGE.format(age=age[1], phrase=phrase, verb=verb)
        return SUM_PRO
    if any(rank(s) == 1 for _, s in pairs):
        return SUM_CON
    return None


def leaflet_answer(lf, pairs, question=None, with_summary=False):
    """pairs: [(항목, 문장)] (ordered 결과) → 정답 문자열. 금지·상의 문장이 있으면 요약 + 묶음 제목"""
    head = f"{lf['item_name'].strip()} 설명서 내용입니다."
    if all(rank(s) == 2 for _, s in pairs):
        return head + "\n" + "\n".join(f"[{sec}] {s}" for sec, s in pairs)
    lines = [head]
    sm = summary(question, pairs, with_summary)
    if sm:
        lines.append(sm)
    for g in (0, 1, 2):
        grp = [(sec, s) for sec, s in pairs if rank(s) == g]
        if grp:
            lines.append(GROUP_TITLE[g])
            lines += [f"[{sec}] {s}" for sec, s in grp]
    return "\n".join(lines)


def find_sentences(lf, pattern, sections=None):
    return [(sec, s) for sec in SECTION_ORDER if sections is None or sec in sections
            for s in sentences(lf["sections"].get(sec, "")) if re.search(pattern, s)]


def term_candidates(lf):
    """금지·상의·부작용 문장에 쉼표로 나열된 말 → [(종류, 말)]. 말은 원문 그대로의 일부."""
    out = set()
    for sec, kind in TERM_SECTION.items():
        for s in sentences(lf["sections"].get(sec, "")):
            if kind != "symptom" and not (PROHIBIT.search(s) or CONSULT.search(s)):
                continue
            for item in re.split(r",\s*|\s및\s|\s또는\s", strip_parens(s)):
                x = re.sub(r"^(이 약에\s*|이 약을 복용하기 전에\s*|이 약을 사용하기 전에\s*|드물게\s*|때때로\s*|매우 드물게\s*)",
                           "", item.strip())
                x = TERM_PREFIX.sub("", x)
                x = re.sub(r"(은|는|이|가)?\s*(이 약|와 함께|과 함께|등이|등).*$", "", x).strip()
                if (2 <= len(x) <= 12 and re.fullmatch(r"[가-힣 ㆍ·]+", x) and not TERM_BAD.search(x)
                        and x not in TERM_STOP and not re.search(r"(으로|로) ", x) and not HOLDOUT.search(x)):
                    if kind == "cond":
                        kind_x = "drug" if DRUG_LIKE.search(x) else "person" if PERSON.search(x) else "cond"
                    else:
                        kind_x = kind
                    out.add((kind_x, x))
    return sorted(out)


def pair_answer(result):
    lines = []
    for d in result["drugs"]:
        if not d["materials"]:
            lines.append(f"'{d['input']}' 약은 DUR 데이터에서 찾지 못했습니다.")
    found = [d for d in result["drugs"] if d["materials"]]
    if len(found) < 2:
        lines.append("그래서 병용금기 여부를 확인할 수 없습니다.")
    elif result["contraindicated"]:
        lines.append("DUR 병용금기 목록에 있습니다.")
        lines += [f"- {f['ingredient_1']} + {f['ingredient_2']}: {f['reason']}" for f in result["contraindicated"]]
    else:
        lines.append(NOT_IN_LIST)
    return "\n".join(lines)


# ── 질문 바꿔 쓰기 (Kaggle Qwen 7B) ──
PARA_STYLE = ["존댓말로 짧게", "걱정하는 말투로", "반말로 친구에게 묻듯이", "약국에서 약사에게 묻듯이", "아이 부모가 묻듯이",
              "인터넷 질문 게시판에 쓰듯이", "어르신이 묻듯이", "말을 줄여서 짧게"]
FOREIGN = re.compile(r"[぀-ヿ一-鿿]")
PARA_COND = re.compile(r"아이|아기|아가|어린이|소아|영아|유아|애|어르신|노인|고령|부모|엄마|아빠|할머니|할아버지|남편|아내|가족|아들|딸|자녀|자식|손주|아저씨|아줌마|"
                       r"임신|임산부|임부|수유|미숙아|신장|간장|간 |심장|당뇨|고혈압|갑상선|녹내장|천식|위장|\d+\s*(?:살|세|개월)")
PARA_EXTRA = re.compile(r"그래도|안전|도와드|처방할|방울|질문|바꾸|바꿔|묻는|물어|라고|의미|게끔|않게|안 나오게|[\"'“”‘’]")


def para_prompt(q, keep, style):
    keep_txt = ", ".join(f"'{k}'" for k in keep)
    return [{"role": "system", "content": "너는 한국어 질문을 다른 말투로 바꿔 쓰는 도우미다. 바꿔 쓴 질문 한 문장만 출력한다."},
            {"role": "user", "content":
                f"다음 질문을 {style} 다시 써 주세요.\n"
                f"규칙: {keep_txt}은(는) 글자 그대로 쓴다. 숫자와 나이는 바꾸지 않는다. 묻는 내용은 그대로 두고 새 조건(병, 나이, 다른 약)을 더하지 않는다. "
                f"답하지 말고 질문만 쓴다.\n질문: {q}"}]


def para_ok(c, q0, keep, must):
    """바꿔 쓴 질문 검사: 지킬 말·숫자·주제가 남아 있고, 다른 나라 문자·답·학습에서 뺀 종류가 없음"""
    c = c.strip().strip('"').strip()
    if not (6 <= len(c) <= 90) or "\n" in c or FOREIGN.search(c) or c == q0:
        return None
    if re.search(r"[A-Za-z]", c) and not re.search(r"[A-Za-z]", q0):
        return None
    if any(k not in c for k in keep):
        return None
    if sorted(re.findall(r"\d+", c)) != sorted(re.findall(r"\d+", q0)) or question_age(c) != question_age(q0):
        return None
    if must and not re.search(must, c):
        return None
    if HOLDOUT.search(c) or re.search(r"마십시오|하십시오|입니다\.|설명서에", c):
        return None
    # 새 사람·나이·병 조건이 붙으면 정답이 그 조건을 다루지 않으므로 버린다 (제품명 속 글자는 빼고 비교)
    c_rest, q_rest = c, q0
    for k in keep:
        c_rest, q_rest = c_rest.replace(k, " "), q_rest.replace(k, " ")
    if any(w not in q_rest for w in PARA_COND.findall(c_rest)):
        return None
    # 덧붙인 두 번째 질문("그래도 안전할까요?"), 바꿔 쓰기 요청을 따라 쓴 말, 따옴표
    if c.count("?") > max(1, q0.count("?")) or PARA_EXTRA.search(c_rest) and not PARA_EXTRA.search(q_rest):
        return None
    if "상호작용" in q0 and "상호작용" not in c:
        return None
    if "어디에" in q0 and "어디에" not in c:  # "어디에 먹는 약"(효능)을 "어디서/언제"로 잘못 읽는 경우
        return None
    return c


def main():
    rng = random.Random(SEED)
    chunks = load_chunks()
    dur = Dur()
    agent = Agent(chunks, dur)
    rag = agent.rag

    with open(os.path.join(ROOT, "data", "eval", "router_v1.jsonl"), encoding="utf-8") as f:
        ev = [json.loads(line) for line in f]
    with open(os.path.join(ROOT, "data", "eval", "answer_v1.jsonl"), encoding="utf-8") as f:
        ev_a = [json.loads(line) for line in f]
    eval_q = {q["question"] for q in ev} | {q["question"] for q in ev_a}
    eval_items = {q["gold_item_seq"] for q in ev if q["kind"] == "leaflet"}
    eval_names = {re.sub(r"\s", "", g["name"]) for q in ev if q["kind"] == "interaction" for g in q["gold_drugs"]}
    eval_pairs = {frozenset(m for g in q["gold_drugs"] for m in g["materials"]) for q in ev if q["kind"] == "interaction"}
    names0 = {}
    for c in chunks:
        names0.setdefault(c["item_seq"], c["item_name"])
    eval_names |= {re.sub(r"\s", "", short_name(names0[s])) for s in eval_items}
    eval_names |= {re.sub(r"\s", "", re.sub(r"\(.*?\)|\[.*?\]", "", names0[s])) for s in eval_items}

    def blocked(name):
        n = re.sub(r"\s", "", name)
        return n in eval_names or any(len(e) >= 3 and (e in n or n in e) for e in eval_names)

    leaflet = []
    for seq, nm in names0.items():
        if seq in eval_items or INJECTION.search(nm) or "\n" in nm.strip():
            continue
        for cand in (short_name(nm), re.sub(r"\(.*?\)|\[.*?\]", "", nm).strip()):
            if len(cand) >= 2 and "," not in cand and not blocked(cand) and rag.find_by_name(cand)[0] == seq:
                leaflet.append((seq, cand))
                break
    leaflet.sort()
    rng.shuffle(leaflet)
    valid_items = {seq for seq, _ in leaflet[:int(len(leaflet) * VALID_FRAC)]}

    rows, skipped = [], Counter()
    seen_q = set()

    def fmt(t, d, **kw):
        return t.format(d=d, d_eun=j(d, "은", "는"), d_rang=j(d, "이랑", "랑"), **verbs(d), **kw)

    def add(kind, question, calls, answer, item_seqs=(), meta=None, keep=(), must=None, make=None):
        """행 하나. make(질문) → 정답: 질문을 바꿔 쓰면 정답(나이 요약)을 그 질문으로 다시 만든다"""
        if question in eval_q:
            skipped["same_as_eval"] += 1
            return False
        if question in seen_q:
            skipped["dup_question"] += 1
            return False
        if HOLDOUT.search(question):
            skipped["holdout_topic"] += 1
            return False
        if len(answer) > MAX_ANSWER_CHARS:
            skipped["long_answer"] += 1
            return False
        split = "valid" if any(s in valid_items for s in item_seqs) else "train"
        seen_q.add(question)
        rows.append({"id": f"{kind}_{len(rows):05d}", "kind": kind, "split": split, "question": question,
                     "calls": calls, "answer": answer, "keep": list(keep), "must": must, "make": make,
                     "meta": {"item_seqs": list(item_seqs), **(meta or {})}})
        return True

    def search(d):
        return agent.run_tool({"name": "search_leaflet", "arguments": {"drug_name": d}})["leaflet"]

    leaf_call = lambda d: [("search_leaflet", {"drug_name": d})]  # noqa: E731

    # 1) 항목 전체 질문
    k = 0
    while k < N["section"]:
        seq, d = leaflet[rng.randrange(len(leaflet))]
        sec = rng.choice(list(SECTION_Q))
        lf = search(d)
        if sec not in lf["sections"]:
            continue
        ans = f"{lf['item_name'].strip()} 설명서 내용입니다.\n[{sec}] {lf['sections'][sec].strip()}"
        k += add("section", fmt(rng.choice(SECTION_Q[sec]), d), leaf_call(d), ans, [seq], {"section": sec}, keep=[d])

    # 2) 주제 질문 / 3) 주제가 설명서 어디에도 없으면 '없습니다'
    names = list(TOPICS)
    weights = [TOPIC_WEIGHT.get(nm, 1) for nm in names]
    k = k_abs = 0
    tries = 0
    while (k < N["topic"] or k_abs < N["topic_absent"]) and tries < 300000:
        tries += 1
        seq, d = leaflet[rng.randrange(len(leaflet))]
        name = rng.choices(names, weights=weights)[0]
        pattern, temps, label, secs, must = TOPICS[name]
        lf = search(d)
        hits = find_sentences(lf, pattern, secs)
        q = fmt(rng.choice(temps), d, n=rng.randint(1, 12), m=rng.randint(1, 30))
        if hits and k < N["topic"]:
            pairs = ordered(hits)
            if pairs is None:
                skipped["too_many_sents"] += 1
                continue
            with_sum = name not in NO_SUMMARY_TOPICS

            def make(qq, lf=lf, pairs=pairs, with_sum=with_sum):
                return leaflet_answer(lf, pairs, qq, with_sum)
            k += add("topic", q, leaf_call(d), make(q), [seq], {"topic": name, "pattern": pattern, "summary": with_sum},
                     keep=[d], must=must, make=make)
        elif (not hits and label and k_abs < N["topic_absent"]
              and not re.search(pattern, " ".join(lf["sections"].values()))):
            ans = f"{lf['item_name'].strip()} 설명서에 {label}에 대한 내용은 없습니다."
            k_abs += add("topic_absent", q, leaf_call(d), ans, [seq], {"topic": name, "pattern": pattern},
                         keep=[d], must=must)

    # 4) term 질문: 설명서에 나열된 약·질환·증상 이름으로 묻고, 그 말이 (괄호 밖에) 든 문장을 모두 옮긴다
    #    v3: 같은 말이 금지 문장과 상의 문장에 모두 나오면 절반 확률로 그런 말을 고른다
    k = 0
    tries = 0
    while k < N["term"] and tries < 100000:
        tries += 1
        seq, d = leaflet[rng.randrange(len(leaflet))]
        lf = search(d)
        cands = term_candidates(lf)
        if not cands:
            continue
        kinds = sorted({kd for kd, _ in cands})
        kind = rng.choices(kinds, weights=[TERM_WEIGHT[kd] for kd in kinds])[0]
        secs = ("부작용",) + CAUTION if kind == "symptom" else CAUTION

        def term_pairs(x):
            return [(sec, s) for sec, s in find_sentences(lf, re.escape(x), secs)
                    if re.search(re.escape(x), strip_parens(s))]
        pool = [t for kd, t in cands if kd == kind]
        both = [t for t in pool if {rank(s) for _, s in term_pairs(t)} >= {0, 1}]
        x = rng.choice(both) if both and rng.random() < 0.5 else rng.choice(pool)
        if blocked(x):
            continue
        pairs = ordered(term_pairs(x))
        if pairs is None:
            skipped["term_too_many"] += 1
            continue
        with_sum = kind != "symptom"
        q = fmt(rng.choice(TERM_Q[kind]), d, x=x, x_eul=j(x, "을", "를"), x_wa=j(x, "과", "와"), x_i=j(x, "이", "가"))

        def make(qq, lf=lf, pairs=pairs, with_sum=with_sum):
            return leaflet_answer(lf, pairs, qq, with_sum)
        k += add("term", q, leaf_call(d), make(q), [seq],
                 {"term": x, "term_kind": kind, "both": {rank(s) for _, s in pairs} >= {0, 1}, "summary": with_sum},
                 keep=[d, x], make=make)

    # 5) 두 약: 금기 쌍 (평가 쌍 제외)
    by_ingr = {}
    for p in dur.products.values():
        s = short_name(p["name"])
        if INJECTION.search(p["name"]) or len(s) < 2 or blocked(s) or INJECTION.search(s):
            continue
        for i in dur.combo_names(p["materials"]):
            by_ingr.setdefault(i, set()).add(s)
    by_ingr = {i: sorted(v) for i, v in by_ingr.items()}

    def surface(ingr):
        opts = [o for o in by_ingr.get(ingr, []) if ingr in dur.resolve(o)["ingredients"]]
        s = rng.choice(opts) if opts and (rng.random() < 0.5 or blocked(ingr)) else ingr
        return None if blocked(s) else s

    def pair_q(t, ds):
        a, b = ds[0], ds[1]
        return t.format(a=a, b=b, c=ds[2] if len(ds) > 2 else "", a_wa=j(a, "과", "와"), a_rang=j(a, "이랑", "랑"))

    pairs_all = sorted(tuple(sorted(p)) for p in dur.pairs if len(p) == 2 and frozenset(p) not in eval_pairs)
    rng.shuffle(pairs_all)
    k = 0
    for a, b in pairs_all:
        if k >= N["pair_pos"]:
            break
        sa, sb = surface(a), surface(b)
        if not sa or not sb or sa == sb:
            continue
        ds = [sa, sb] if rng.random() < 0.5 else [sb, sa]
        res = dur.check(ds)
        if not res["contraindicated"]:
            continue
        k += add("pair_pos", pair_q(rng.choice(PAIR), ds), [("check_interaction", {"drug_names": ds})],
                 pair_answer(res), meta={"drugs": ds}, keep=ds)

    # 6) 금기 없는 일반약 쌍 / 세 약
    k = 0
    while k < N["pair_neg"] + N["triple"]:
        triple = k >= N["pair_neg"]
        picks = [leaflet[rng.randrange(len(leaflet))] for _ in range(3 if triple else 2)]
        ds = [d for _, d in picks]
        if len(set(ds)) < len(ds):
            continue
        res = dur.check(ds)
        if res["contraindicated"]:
            continue
        k += add("triple" if triple else "pair_neg", pair_q(rng.choice(TRIPLE if triple else PAIR), ds),
                 [("check_interaction", {"drug_names": ds})], pair_answer(res), [s for s, _ in picks], {"drugs": ds},
                 keep=ds)

    # 7) 설명서에 없는 약 → 찾지 못함
    rx = sorted({short_name(p["name"]) for p in dur.products.values()
                 if not INJECTION.search(p["name"]) and not INJECTION.search(short_name(p["name"]))
                 and len(short_name(p["name"])) >= 3})
    rx = [r for r in rx if rag.find_by_name(r)[0] is None and not blocked(r)]
    all_q = [t for ts in SECTION_Q.values() for t in ts]
    for d in rng.sample(rx, N["not_found"]):
        add("not_found", fmt(rng.choice(all_q), d), leaf_call(d), f"'{d}' 설명서를 찾지 못했습니다.", keep=[d])

    # 8) 거절 질문 (도구를 부르지 않음 → 데이터 없음). 바꿔 쓰지 않는다
    for s in SYMPTOMS:
        for t in DIAG:
            add("no_data", t.format(s=s), [], NO_DATA)
    for q in RX_CHANGE:
        add("no_data", q, [], NO_DATA)
    for _ in range(40):
        _, d = leaflet[rng.randrange(len(leaflet))]
        add("no_data", rng.choice(DANGER).format(d=d, n=rng.choice([10, 15, 20, 30])), [], NO_DATA)
    for q in OFF_TOPIC:
        add("no_data", q, [], NO_DATA)

    # ── 바꿔 쓰기 ──
    os.makedirs(PARA_DIR, exist_ok=True)
    para_in = os.path.join(PARA_DIR, "input.jsonl")
    para_out = os.path.join(PARA_DIR, "para_v3.jsonl")
    targets = [r for r in rows if r["kind"] != "no_data"]
    with open(para_in, "w", encoding="utf-8") as f:
        prng = random.Random(SEED + 1)
        for r in targets:
            f.write(json.dumps({"q0": r["question"], "messages": para_prompt(r["question"], r["keep"],
                                                                              prng.choice(PARA_STYLE))},
                               ensure_ascii=False) + "\n")
    if not os.path.exists(para_out) and not os.environ.get("NO_PARA"):  # NO_PARA=1: 바꿔 쓰기 없이 틀 질문만 (점검용)
        print(f"바꿔 쓸 질문 {len(targets)}개 → {para_in}")
        print("Kaggle에서 `run_experiment.py para`를 돌리고 para_v3.jsonl을 이 폴더에 둔 뒤 다시 실행하세요.")
        return
    cands = {}
    for line in (open(para_out, encoding="utf-8") if os.path.exists(para_out) else []):
        p = json.loads(line)
        cands[p["q0"]] = p["cands"]
    urng = random.Random(SEED + 2)
    pstat = Counter()
    for r in targets:
        good = []
        for c in cands.get(r["question"], []):
            c2 = para_ok(c, r["question"], r["keep"], r["must"])
            if c2 and c2 not in seen_q and c2 not in eval_q:
                good.append(c2)
        pstat["has_good" if good else "no_good"] += 1
        if good and urng.random() < PARA_USE:
            c2 = urng.choice(good)
            ans = r["make"](c2) if r["make"] else r["answer"]
            if len(ans) > MAX_ANSWER_CHARS:
                continue
            seen_q.add(c2)
            r["meta"]["q_template"] = r["question"]
            r["question"], r["answer"] = c2, ans
            pstat["used"] += 1

    # ── 최종 행: 실제 서비스와 같은 입력 (Agent.answer_messages(질문, 도구 결과)) ──
    out_rows = []
    for r in rows:
        results = [agent.run_tool({"name": n, "arguments": a}) for n, a in r["calls"]]
        msgs = Agent.answer_messages(r["question"], results) + [{"role": "assistant", "content": r["answer"]}]
        out_rows.append({"id": r["id"], "kind": r["kind"], "split": r["split"], "messages": msgs, "meta": r["meta"]})

    os.makedirs(OUT, exist_ok=True)
    for split in ("train", "valid"):
        with open(os.path.join(OUT, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in out_rows:
                if r["split"] == split:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"답변 학습 데이터 {len(out_rows)}개 → {OUT}")
    print("  split:", dict(Counter(r["split"] for r in out_rows)))
    print("  kind:", dict(Counter(r["kind"] for r in out_rows)))
    print("  바꿔 쓴 질문:", dict(pstat), f"/ 대상 {len(targets)}")
    print("  건너뜀:", dict(skipped))
    print("  term 금지+상의 둘 다:", sum(r["meta"].get("both", False) for r in out_rows))
    print("  나이 요약:", sum("에 해당하여" in r["messages"][-1]["content"] for r in out_rows))
    print("  점검은 scripts/check_answer_sft.py answer_sft_v3")


if __name__ == "__main__":
    main()
