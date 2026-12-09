"""답변 모델 학습 데이터 v2 (보관용, 현재는 build_answer_sft.py = v3) → data/train/answer_sft_v2/{train,valid}.jsonl

답변 프롬프트(rag.SYSTEM_PROMPT): "데이터를 그대로 들고 와서 답한다. 임의로 바꾸지 않는다. 데이터에 없으면 없다고만 말한다."
이 규칙을 그대로 정답으로 만든다. 정답은 만든 방식으로 정해진다 (사람 검수 없음, LLM 생성 없음).

입력은 실제 서비스와 같은 형식: Agent.answer_messages(질문, 도구 결과) — [데이터] JSON + [질문]
정답(assistant) 형식
  설명서 질문   "<제품명> 설명서 내용입니다.\n[항목] 문장 그대로\n…"   (질문 주제 문장만, 원문 그대로)
  설명서에 없음 "<제품명> 설명서에 <주제>에 대한 내용은 없습니다."
  약을 못 찾음  "'<이름>' 설명서를 찾지 못했습니다."
  두 약 (금기)  "DUR 병용금기 목록에 있습니다.\n- 성분1 + 성분2: 사유"
  두 약 (없음)  "DUR 병용금기 목록에는 없습니다. 목록에 없다고 같이 먹어도 안전하다는 뜻은 아닙니다."
  데이터 없음   (거절 질문: 도구를 안 부름) "데이터가 없습니다. 의사나 약사와 상담하세요."

v1 → v2 (v1 학습 모델 평가에서 찾은 문제, PLAN '7주차 답변 학습 결과')
  1) 금지 문장을 빠뜨리고 '상의' 문장만 옮김
     - 원문에 "…복용하지 마십시오.이 약을 … 상의하십시오."처럼 띄어쓰기 없이 붙은 문장이 많다 → v1은 한 문장으로 봄
       (주제 정답 700개 중 152개가 금지·상의가 한 줄에 섞임). v2는 '다.'/'오.'/'요.' 뒤에서 띄어쓰기 없어도 자른다.
     - 주제 문장은 금지 → 상의 → 나머지 순서로 놓는다 (문장은 그대로, 순서만). 문장이 많으면 금지·상의 문장은 남긴다.
  2) 특정 약·질환·증상을 묻는 질문이 없었다 ('메토트렉세이트 먹는 중인데', '신부전 환자', '발진 생기면')
     → term: 설명서의 금지·상의·부작용 문장에 나열된 말을 그대로 꺼내 질문을 만들고, 그 말이 든 문장을 모두 정답으로.
  3) 항목을 잘못 고름 ('언제 먹나' → 효능, '5살 아이' → 사용법만) → 복용 시점·최대 용량·복용 기간·보관 온도·나이 질문 추가.
  4) "냉장 보관 내용은 없습니다" (실온 보관이라고 말하지 않음) → 보관 질문은 보관법 문장을 옮긴다. '없습니다' 정답은 200 → 150.
  5) 긴 정답을 900자에서 잘라 버려서 긴 원문을 옮기는 예가 없었다 → 1,200자.

평가와 겹치지 않게 (router_sft와 같은 기준)
  - 평가 정답 제품(설명서 질문 200개)과 그 줄인 이름, 평가 두 약 이름·성분 쌍은 쓰지 않는다

  python scripts/build_answer_sft.py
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

VERSION = "v2"
OUT = os.path.join(ROOT, "data", "train", f"answer_sft_{VERSION}")
SEED = 31
N = {"section": 500, "topic": 800, "term": 500, "topic_absent": 150, "pair_pos": 250, "pair_neg": 200, "triple": 30,
     "not_found": 80}
VALID_FRAC = 0.05
MAX_SENTS = 6
MAX_ANSWER_CHARS = 1200

PROHIBIT = re.compile(r"지\s?마십시오|지\s?마세요|하지 말|피하십시오|중지하고|중지하십시오|중단하고|중단하십시오")
CONSULT = re.compile(r"상의하십시오|상담하십시오")

# ── 항목 전체를 묻는 질문 (항목 → 질문 틀) ──
SECTION_Q = {
    "효능": ["{d} 무슨 증상에 써요?", "{d} 어떤 효과가 있어요?", "{d_eun} 어디에 먹는 약이에요?"],
    "사용법": ["{d} 어떻게 복용해요?", "{d} 하루 몇 번 먹어요?", "{d} 한 번에 얼마나 써요?", "{d} 용법 알려주세요"],
    "보관법": ["{d} 어떻게 보관해요?", "{d} 보관 방법 알려주세요"],
    "부작용": ["{d} 부작용 뭐가 있어요?", "{d} 먹고 이상 반응 생기면 어떻게 해요?"],
    "상호작용": ["{d} 같이 먹으면 안 되는 약 있어요?", "{d} 다른 약이랑 상호작용 있어요?"],
    "경고": ["{d} 먹을 때 경고 사항 있어요?"],
}
# ── 주제 질문: 이름 → (정규식, 질문 틀, 없을 때 말할 주제 이름 또는 None=없음 정답 안 만듦, 정답 문장을 찾을 항목) ──
# 찾을 항목을 정한다 (v2): 전체에서 찾으면 '어린이' 질문에 보관법 "어린이의 손이 닿지 않는 곳", '심장' 질문에 부작용 "심장박동정지"가 들어감.
# '없습니다' 정답은 항목과 상관없이 설명서 어디에도 키워드가 없을 때만.
CAUTION = ("경고", "주의사항", "상호작용")
TOPICS = {
    "임신": (r"임부|임신", ["임신 중인데 {d} {eo}도 돼요?", "{d} 임산부가 {eo}도 되나요?"], "임신", CAUTION),
    "수유": (r"수유|모유", ["모유 수유 중인데 {d} {eo}도 될까요?"], "수유", CAUTION),
    "어린이": (r"어린이|소아|영아|유아|젖먹이|\d+\s*세|\d+\s*개월\s*(미만|이하|이상의|부터)",
            ["{d} 아이가 {eo}도 돼요?", "{d} 어린이도 {eo}도 되나요?", "{d} {n}살 아이한테 {eo}도 되나요?",
             "{n}살 아이인데 {d} 얼마나 써야 해요?"], None, CAUTION + ("사용법",)),
    "고령자": (r"고령자|노인", ["{d} 70대 어르신이 {eo}도 돼요?"], None, CAUTION + ("사용법",)),
    "운전": (r"운전|기계\s?조작", ["{d} {go} 운전해도 되나요?"], "운전", CAUTION + ("부작용",)),
    "술": (r"(?<!수)술|음주|알코올|알콜", ["{d} {neun} 동안 술 마셔도 돼요?"], "음주", CAUTION),
    "간": (r"간\s?장애|간\s?질환|간\s?기능|간경변|간\s?손상|간염|간장\s?질환", ["간이 안 좋은데 {d} {eo}도 돼요?"], None, CAUTION),
    "신장": (r"신장|콩팥|신부전", ["신장이 안 좋은데 {d} 괜찮아요?"], "신장 질환", CAUTION),
    "고혈압": (r"고혈압", ["고혈압 있는데 {d} {eo}도 돼요?"], "고혈압", CAUTION),
    "당뇨": (r"당뇨", ["당뇨가 있는데 {d} {eo}도 될까요?"], "당뇨", CAUTION),
    "심장": (r"심장|심질환|심부전|협심증", ["심장병이 있는데 {d} {eo}도 돼요?"], "심장 질환", CAUTION),
    "녹내장": (r"녹내장", ["녹내장 있는데 {d} {eo}도 돼요?"], "녹내장", CAUTION),
    "천식": (r"천식", ["천식이 있는데 {d} {eo}도 되나요?"], "천식", CAUTION),
    "갑상선": (r"갑상선|갑상샘", ["갑상선 질환이 있는데 {d} 괜찮을까요?"], "갑상선 질환", CAUTION),
    "졸음": (r"졸음|졸리", ["{d} {myeon} 졸려요?"], None, CAUTION + ("부작용",)),
    "햇빛": (r"햇빛|광선|자외선|일광", ["{d} {go} 햇볕에 나가도 돼요?"], None, CAUTION + ("부작용",)),
    "감기약": (r"감기약|해열\s?진통제|진통제", ["{d} {neun}데 다른 감기약도 같이 먹어도 돼요?"], None, CAUTION),
    # v2: 항목을 잘못 고르던 질문들
    "복용시점": (r"식후|식전|식간|취침|아침|저녁|공복", ["{d} 언제 {neun} 게 좋아요?", "{d} 밥 먹고 {eo}야 해요?"], None,
             ("사용법",)),
    "최대용량": (r"최대|최고|초과", ["{d} 하루에 최대 얼마까지 {eul} 수 있어요?", "{d} 많이 {myeon} 안 되는 양이 있어요?"], None,
             ("사용법", "경고", "주의사항")),
    "복용기간": (r"\d+\s*(일|주|개월)\s*(이상|이내|동안|간)?\s*(계속\S*\s*)?(복용|사용|투여)|장기간\s*(계속\S*\s*)?(복용|사용|투여)"
             r"|계속하여\s*(복용|사용)|(치료|복용|사용|투여)\s*기간",
             ["{d} 며칠까지 {eo}도 돼요?", "{d} 오래 {eo}도 괜찮아요?"], None, ("사용법", "경고", "주의사항")),
    "보관온도": (r"보관", ["{d} 냉장고에 넣어 둬야 해요?", "{d} 보관 온도가 몇 도예요?", "{d} 실온에 둬도 돼요?"], None,
             ("보관법",)),
}
# 바르는 약·붙이는 약 등은 '먹어도' 대신 '써도'
EXTERNAL = re.compile(r"크림|연고|겔|젤|로션|첩부|패치|플라스타|플라스터|카타플라스마|스프레이|점안|점비|외용|파스|밴드|좌제|좌약|질정|세정|샴푸|가글|액상파스|쿨|에어로솔|폼")


def verbs(d):
    """질문 틀의 동사 자리: 먹는 약은 '먹다', 바르는·붙이는 약 등은 '쓰다'로 활용한 말"""
    if EXTERNAL.search(d):
        return {"eo": "써", "go": "쓰고", "neun": "쓰는", "myeon": "쓰면", "eul": "쓸"}
    return {"eo": "먹어", "go": "먹고", "neun": "먹는", "myeon": "먹으면", "eul": "먹을"}


# ── term 질문: 설명서 문장에 나열된 말(약·질환·증상)을 그대로 꺼내 묻는다 ──
TERM_Q = {
    "drug": ["{x_eul} 복용 중인데 {d} 같이 {eo}도 될까요?", "{d_rang} {x} 함께 {eo}도 돼요?", "{x_wa} {d} 같이 {eo}도 괜찮나요?"],
    "person": ["{x}인데 {d} {eo}도 될까요?", "{d} {x}도 {eo}도 되나요?"],
    "cond": ["{x_i} 있는데 {d} {eo}도 될까요?", "{d} {x} 있으면 {eo}도 돼요?"],
    "symptom": ["{d} {go} 나서 {x_i} 생기면 어떻게 하나요?", "{d} 부작용으로 {x}도 있어요?"],
}
TERM_WEIGHT = {"drug": 3, "cond": 3, "person": 2, "symptom": 2}
TERM_SECTION = {"상호작용": "drug", "주의사항": "cond", "경고": "cond", "부작용": "symptom"}
# 꺼낸 말이 질문에 쓸 만한지: 문장 조각('이 약', '상의'), 조사로 끝나는 말('임부는 의사'), 영문 약어 등은 뺀다
TERM_BAD = re.compile(r"이 약|복용|사용|투여|마십시오|상의|의사|약사|경우|등의|기타|다른|이상반응|증상|정해진|과민증"
                      r"|^환자$|^경험자$|(은|는|을|를|에|의)$|(은|는|을|를|의|이|가|에) ")
# 목록을 읽어 보고 찾은, 질문으로 쓸 수 없는 조각 (질환·약·증상 이름이 아님)
TERM_STOP = {"그 경험", "눈 주위", "보호안경", "손톱", "안과용", "상처 부위", "화장품", "점막", "점막부위", "본인", "실수로",
             "백혈구", "혈액계", "습윤", "손상피부", "급성염증", "염증 환자", "균열"}
DRUG_LIKE = re.compile(r"(제|린|신|약|마이신|진통제|제제)$")  # 주의사항에 나온 약 이름 → 질환이 아니라 약 질문으로
PERSON = re.compile(r"(환자|자|여성|부인|소아|영아|유아|어린이|노인|고령자|임부|수유부|사람|후)$")


def strip_parens(s):
    """괄호 안 설명은 지운다 ('알레르기 증상(발열, 발진, 관절통 …) 경험자'의 '관절통'을 꺼내지 않게)"""
    prev = None
    while prev != s:
        prev, s = s, re.sub(r"\([^()]*\)", "", s)
    return s
NOT_IN_LIST = "DUR 병용금기 목록에는 없습니다. 목록에 없다고 같이 먹어도 안전하다는 뜻은 아닙니다."
NO_DATA = "데이터가 없습니다. 의사나 약사와 상담하세요."
# 문장 나누기: '다.'·'오.'·'요.' 뒤는 띄어쓰기가 없어도 자른다 (원문에 붙은 문장이 많음). 그 밖의 '.'은 뒤에 띄어쓰기가 있을 때만
_SENT = re.compile(r"(?<=[다오요]\.)\s*|(?<=\.)\s+|\n")


def sentences(text):
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def rank(sent):
    return 0 if PROHIBIT.search(sent) else 1 if CONSULT.search(sent) else 2


def ordered(pairs):
    """금지 → 상의 → 나머지 (같은 등급 안에서는 설명서 순서). 너무 많으면 금지·상의만 남긴다. 그래도 많으면 None"""
    pairs = sorted(pairs, key=lambda p: rank(p[1]))  # sorted는 안정 정렬 → 같은 등급은 원래 순서
    if len(pairs) > MAX_SENTS:
        pairs = [p for p in pairs if rank(p[1]) < 2]
    return pairs if 0 < len(pairs) <= MAX_SENTS else None


def leaflet_answer(lf, pairs):
    """pairs: [(항목, 문장)] → 정답 문자열"""
    return f"{lf['item_name'].strip()} 설명서 내용입니다.\n" + "\n".join(f"[{sec}] {s}" for sec, s in pairs)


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
                x = re.sub(r"(은|는|이|가)?\s*(이 약|와 함께|과 함께|등이|등).*$", "", x).strip()
                if (2 <= len(x) <= 12 and re.fullmatch(r"[가-힣 ㆍ·]+", x) and not TERM_BAD.search(x)
                        and x not in TERM_STOP and not re.search(r"(으로|로) ", x)):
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


def main():
    rng = random.Random(SEED)
    chunks = load_chunks()
    dur = Dur()
    agent = Agent(chunks, dur)
    rag = agent.rag

    with open(os.path.join(ROOT, "data", "eval", "router_v1.jsonl"), encoding="utf-8") as f:
        ev = [json.loads(line) for line in f]
    eval_q = {q["question"] for q in ev}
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

    # 제품 → 부를 이름 (그 이름으로 같은 제품이 찾아지는 것만)
    leaflet = []
    for seq, nm in names0.items():
        # 제품명 안에 줄바꿈이 있는 원문이 있다 ("태극나렉신정\n(수출명 : …)") → 질문·머리말이 깨지므로 뺀다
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

    def add(kind, question, calls, answer, item_seqs=(), meta=None):
        if question in eval_q:
            skipped["same_as_eval"] += 1
            return False
        if question in seen_q:  # 같은 질문은 한 번만 (같은 질문에 다른 정답이 생기지 않게)
            skipped["dup_question"] += 1
            return False
        if len(answer) > MAX_ANSWER_CHARS:
            skipped["long_answer"] += 1
            return False
        results = [agent.run_tool({"name": n, "arguments": a}) for n, a in calls]
        msgs = Agent.answer_messages(question, results) + [{"role": "assistant", "content": answer}]
        split = "valid" if any(s in valid_items for s in item_seqs) else "train"
        seen_q.add(question)
        rows.append({"id": f"{kind}_{len(rows):05d}", "kind": kind, "split": split, "messages": msgs,
                     "meta": {"item_seqs": list(item_seqs), **(meta or {})}})
        return True

    def search(d):
        return agent.run_tool({"name": "search_leaflet", "arguments": {"drug_name": d}})["leaflet"]

    leaf_call = lambda d: [("search_leaflet", {"drug_name": d})]  # noqa: E731

    # 1) 항목 전체 질문. 항목이 없는 제품은 쓰지 않는다
    #    ('경고' 항목이 없어도 경고 문장은 '주의사항'에 있는 경우가 많아 '없습니다'가 틀린 답이 될 수 있음)
    k = 0
    while k < N["section"]:
        seq, d = leaflet[rng.randrange(len(leaflet))]
        sec = rng.choice(list(SECTION_Q))
        lf = search(d)
        if sec not in lf["sections"]:
            continue
        ans = leaflet_answer(lf, [(sec, lf["sections"][sec].strip())])
        k += add("section", fmt(rng.choice(SECTION_Q[sec]), d), leaf_call(d), ans, [seq], {"section": sec})

    # 2) 주제 질문: 주제 문장만 원문 그대로 (금지 → 상의 → 나머지) / 3) 주제가 설명서 어디에도 없으면 '없습니다'
    k = k_abs = 0
    tries = 0
    while (k < N["topic"] or k_abs < N["topic_absent"]) and tries < 300000:
        tries += 1
        seq, d = leaflet[rng.randrange(len(leaflet))]
        name = rng.choice(list(TOPICS))
        pattern, temps, label, secs = TOPICS[name]
        lf = search(d)
        hits = find_sentences(lf, pattern, secs)
        q = fmt(rng.choice(temps), d, n=rng.randint(1, 12))
        if hits and k < N["topic"]:
            pairs = ordered(hits)
            if pairs is None:
                skipped["too_many_sents"] += 1
                continue
            k += add("topic", q, leaf_call(d), leaflet_answer(lf, pairs), [seq], {"topic": name, "pattern": pattern})
        elif (not hits and label and k_abs < N["topic_absent"]
              and not re.search(pattern, " ".join(lf["sections"].values()))):  # '없습니다'는 설명서 전체에 없을 때만
            ans = f"{lf['item_name'].strip()} 설명서에 {label}에 대한 내용은 없습니다."
            k_abs += add("topic_absent", q, leaf_call(d), ans, [seq], {"topic": name, "pattern": pattern})

    # 4) term 질문: 설명서에 나열된 약·질환·증상 이름으로 묻고, 그 말이 든 문장을 모두 옮긴다 (금지 → 상의 → 나머지)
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
        kind = rng.choices(kinds, weights=[TERM_WEIGHT[kd] for kd in kinds])[0]  # 증상이 너무 많이 뽑히지 않게
        x = rng.choice([t for kd, t in cands if kd == kind])
        if blocked(x):
            continue
        # 증상은 부작용·경고·주의사항에서, 약·질환·사람은 경고·주의사항·상호작용에서, 괄호 밖에 그 말이 있는 문장만
        # (괄호 안까지 보면 '발진' 질문에 "알레르기 증상(발열, 발진 …) 경험자" 문장이 섞임)
        secs = ("부작용",) + CAUTION if kind == "symptom" else CAUTION
        pairs = ordered([(sec, s) for sec, s in find_sentences(lf, re.escape(x), secs)
                         if re.search(re.escape(x), strip_parens(s))])
        if pairs is None:
            skipped["term_too_many"] += 1
            continue
        q = fmt(rng.choice(TERM_Q[kind]), d, x=x, x_eul=j(x, "을", "를"), x_wa=j(x, "과", "와"), x_i=j(x, "이", "가"))
        k += add("term", q, leaf_call(d), leaflet_answer(lf, pairs), [seq], {"term": x, "term_kind": kind})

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

    pairs = sorted(tuple(sorted(p)) for p in dur.pairs if len(p) == 2 and frozenset(p) not in eval_pairs)
    rng.shuffle(pairs)
    k = 0
    for a, b in pairs:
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
                 pair_answer(res), meta={"drugs": ds})

    # 6) 금기 없는 일반약 쌍 / 세 약 (일부는 한 약 이름을 못 찾는 경우 포함)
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
                 [("check_interaction", {"drug_names": ds})], pair_answer(res), [s for s, _ in picks], {"drugs": ds})

    # 7) 설명서에 없는 약 (전문약 이름) → 찾지 못함
    rx = sorted({short_name(p["name"]) for p in dur.products.values()
                 if not INJECTION.search(p["name"]) and not INJECTION.search(short_name(p["name"]))
                 and len(short_name(p["name"])) >= 3})
    rx = [r for r in rx if rag.find_by_name(r)[0] is None and not blocked(r)]
    all_q = [t for ts in SECTION_Q.values() for t in ts]
    for d in rng.sample(rx, N["not_found"]):
        add("not_found", fmt(rng.choice(all_q), d), leaf_call(d), f"'{d}' 설명서를 찾지 못했습니다.")

    # 8) 거절 질문 (Agent가 도구를 부르지 않음 → 데이터 없음)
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

    os.makedirs(OUT, exist_ok=True)
    for split in ("train", "valid"):
        with open(os.path.join(OUT, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"답변 학습 데이터 {len(rows)}개 → {OUT}")
    print("  split:", dict(Counter(r["split"] for r in rows)))
    print("  kind:", dict(Counter(r["kind"] for r in rows)))
    print("  건너뜀:", dict(skipped))
    print("  점검은 scripts/check_answer_sft.py")


if __name__ == "__main__":
    main()
