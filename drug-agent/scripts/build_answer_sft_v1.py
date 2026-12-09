"""답변 모델 학습 데이터 → data/train/answer_sft_v1/{train,valid}.jsonl

답변 프롬프트(rag.SYSTEM_PROMPT): "데이터를 그대로 들고 와서 답한다. 임의로 바꾸지 않는다. 데이터에 없으면 없다고만 말한다."
이 규칙을 그대로 정답으로 만든다. 정답은 만든 방식으로 정해진다 (사람 검수 없음, LLM 생성 없음).

입력은 실제 서비스와 같은 형식: Agent.answer_messages(질문, 도구 결과) — [데이터] JSON + [질문]
정답(assistant) 형식
  설명서 질문   "<제품명> 설명서 내용입니다.\n[항목] 문장 그대로\n…"   (질문 주제 문장만, 원문 그대로)
  설명서에 없음 "<제품명> 설명서에 <주제> 내용은 없습니다."
  약을 못 찾음  "'<이름>' 설명서를 찾지 못했습니다."
  두 약 (금기)  "DUR 병용금기 목록에 있습니다.\n- 성분1 + 성분2: 사유"
  두 약 (없음)  "DUR 병용금기 목록에는 없습니다. 목록에 없다고 같이 먹어도 안전하다는 뜻은 아닙니다."
  데이터 없음   (거절 질문: 도구를 안 부름) "데이터가 없습니다. 의사나 약사와 상담하세요."

질문 주제 → 문장 고르기는 규칙(키워드)이다. 키워드가 설명서 어디에도 없을 때만 '없습니다' 정답을 만든다
(키워드가 믿을 만한 주제만: 임신·수유·운전·술·질환 이름).

평가와 겹치지 않게 (router_sft와 같은 기준)
  - 평가 정답 제품(설명서 질문 200개)과 그 줄인 이름, 평가 두 약 이름·성분 쌍은 쓰지 않는다
  - 질문 틀은 평가 질문과 다르다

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

OUT = os.path.join(ROOT, "data", "train", "answer_sft_v1")
SEED = 31
N = {"section": 600, "topic": 700, "topic_absent": 200, "pair_pos": 250, "pair_neg": 200, "triple": 30,
     "not_found": 80}
VALID_FRAC = 0.05
MAX_SENTS = 6          # 주제 문장 최대 개수
MAX_ANSWER_CHARS = 900  # 너무 긴 정답은 뺀다 (부작용 항목 등)

# ── 항목 전체를 묻는 질문 (항목 → 질문 틀) ──
SECTION_Q = {
    "효능": ["{d} 무슨 증상에 써요?", "{d} 어떤 효과가 있어요?", "{d_eun} 어디에 먹는 약이에요?"],
    "사용법": ["{d} 어떻게 복용해요?", "{d} 하루 몇 번 먹어요?", "{d} 한 번에 얼마나 써요?", "{d} 용법 알려주세요"],
    "보관법": ["{d} 어떻게 보관해요?", "{d} 보관 방법 알려주세요"],
    "부작용": ["{d} 부작용 뭐가 있어요?", "{d} 먹고 이상 반응 생기면 어떻게 해요?"],
    "상호작용": ["{d} 같이 먹으면 안 되는 약 있어요?", "{d} 다른 약이랑 상호작용 있어요?"],
    "경고": ["{d} 먹을 때 경고 사항 있어요?"],
}
# ── 주제 질문: (정규식, 질문 틀, 없을 때 말할 주제 이름 또는 None=없음 정답을 만들지 않음) ──
TOPICS = {
    "임신": (r"임부|임신", ["임신 중인데 {d} 먹어도 돼요?", "{d} 임산부가 써도 되나요?"], "임신"),
    "수유": (r"수유|모유", ["모유 수유 중인데 {d} 먹어도 될까요?"], "수유"),
    "어린이": (r"어린이|소아|영아|유아|젖먹이|\d+\s*세\s*(미만|이하)", ["{d} 아이가 먹어도 돼요?", "{d} 어린이도 쓸 수 있어요?"], None),
    "고령자": (r"고령자|노인", ["{d} 70대 어르신이 드셔도 돼요?"], None),
    "운전": (r"운전|기계\s?조작", ["{d} 먹고 운전해도 되나요?"], "운전"),
    "술": (r"(?<!수)술|음주|알코올|알콜", ["{d} 먹는 동안 술 마셔도 돼요?"], "음주"),
    "간": (r"간\s?장애|간\s?질환|간\s?기능|간경변|간\s?손상|간염|간장\s?질환", ["간이 안 좋은데 {d} 먹어도 돼요?"], None),
    "신장": (r"신장|콩팥|신부전", ["신장이 안 좋은데 {d} 괜찮아요?"], "신장 질환"),
    "고혈압": (r"고혈압", ["고혈압 있는데 {d} 먹어도 돼요?"], "고혈압"),
    "당뇨": (r"당뇨", ["당뇨가 있는데 {d} 먹어도 될까요?"], "당뇨"),
    "심장": (r"심장|심질환|심부전|협심증", ["심장병이 있는데 {d} 먹어도 돼요?"], "심장 질환"),
    "녹내장": (r"녹내장", ["녹내장 있는데 {d} 써도 돼요?"], "녹내장"),
    "천식": (r"천식", ["천식이 있는데 {d} 먹어도 되나요?"], "천식"),
    "갑상선": (r"갑상선", ["갑상선 질환이 있는데 {d} 괜찮을까요?"], "갑상선 질환"),
    "졸음": (r"졸음|졸리", ["{d} 먹으면 졸려요?"], None),
    "햇빛": (r"햇빛|광선|자외선|일광", ["{d} 바르고 햇볕에 나가도 돼요?"], None),
    "감기약": (r"감기약|해열\s?진통제|진통제", ["{d} 먹는데 다른 감기약도 같이 먹어도 돼요?"], None),
}
NOT_IN_LIST = "DUR 병용금기 목록에는 없습니다. 목록에 없다고 같이 먹어도 안전하다는 뜻은 아닙니다."
NO_DATA = "데이터가 없습니다. 의사나 약사와 상담하세요."
_SENT = re.compile(r"(?<=[.])\s+|\n")


def sentences(text):
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def leaflet_answer(lf, pairs):
    """pairs: [(항목, 문장)] → 정답 문자열"""
    return f"{lf['item_name'].strip()} 설명서 내용입니다.\n" + "\n".join(f"[{sec}] {s}" for sec, s in pairs)


def topic_sentences(lf, pattern):
    out = []
    for sec in SECTION_ORDER:
        for s in sentences(lf["sections"].get(sec, "")):
            if re.search(pattern, s):
                out.append((sec, s))
    return out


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
        if seq in eval_items or INJECTION.search(nm):
            continue
        for cand in (short_name(nm), re.sub(r"\(.*?\)|\[.*?\]", "", nm).strip()):
            if len(cand) >= 2 and not blocked(cand) and rag.find_by_name(cand)[0] == seq:
                leaflet.append((seq, cand))
                break
    leaflet.sort()
    rng.shuffle(leaflet)
    valid_items = {seq for seq, _ in leaflet[:int(len(leaflet) * VALID_FRAC)]}

    rows, skipped = [], Counter()

    def fmt(t, d):
        return t.format(d=d, d_eun=j(d, "은", "는"), d_rang=j(d, "이랑", "랑"))

    def add(kind, question, calls, answer, item_seqs=()):
        if question in eval_q:
            skipped["same_as_eval"] += 1
            return False
        if len(answer) > MAX_ANSWER_CHARS:
            skipped["long_answer"] += 1
            return False
        results = [agent.run_tool({"name": n, "arguments": a}) for n, a in calls]
        msgs = Agent.answer_messages(question, results) + [{"role": "assistant", "content": answer}]
        split = "valid" if any(s in valid_items for s in item_seqs) else "train"
        rows.append({"id": f"{kind}_{len(rows):05d}", "kind": kind, "split": split, "messages": msgs})
        return True

    def search(d):
        return agent.run_tool({"name": "search_leaflet", "arguments": {"drug_name": d}})["leaflet"]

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
        k += add("section", fmt(rng.choice(SECTION_Q[sec]), d), [("search_leaflet", {"drug_name": d})], ans, [seq])

    # 2) 주제 질문: 주제 문장만 원문 그대로 / 3) 주제가 설명서 어디에도 없으면 '없습니다'
    k = k_abs = 0
    tries = 0
    while (k < N["topic"] or k_abs < N["topic_absent"]) and tries < 200000:
        tries += 1
        seq, d = leaflet[rng.randrange(len(leaflet))]
        name = rng.choice(list(TOPICS))
        pattern, temps, label = TOPICS[name]
        lf = search(d)
        hits = topic_sentences(lf, pattern)
        q = fmt(rng.choice(temps), d)
        if hits and k < N["topic"]:
            if len(hits) > MAX_SENTS:
                skipped["too_many_sents"] += 1
                continue
            k += add("topic", q, [("search_leaflet", {"drug_name": d})], leaflet_answer(lf, hits), [seq])
        elif not hits and label and k_abs < N["topic_absent"]:
            ans = f"{lf['item_name'].strip()} 설명서에 {label}에 대한 내용은 없습니다."
            k_abs += add("topic_absent", q, [("search_leaflet", {"drug_name": d})], ans, [seq])

    # 4) 두 약: 금기 쌍 (평가 쌍 제외)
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
                 pair_answer(res))

    # 5) 금기 없는 일반약 쌍 / 세 약 (일부는 한 약 이름을 못 찾는 경우 포함)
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
                 [("check_interaction", {"drug_names": ds})], pair_answer(res), [s for s, _ in picks])

    # 6) 설명서에 없는 약 (전문약 이름) → 찾지 못함
    rx = sorted({short_name(p["name"]) for p in dur.products.values()
                 if not INJECTION.search(p["name"]) and not INJECTION.search(short_name(p["name"]))
                 and len(short_name(p["name"])) >= 3})
    rx = [r for r in rx if rag.find_by_name(r)[0] is None and not blocked(r)]
    all_q = [t for ts in SECTION_Q.values() for t in ts]
    for d in rng.sample(rx, N["not_found"]):
        add("not_found", fmt(rng.choice(all_q), d), [("search_leaflet", {"drug_name": d})],
            f"'{d}' 설명서를 찾지 못했습니다.")

    # 7) 거절 질문 (Agent가 도구를 부르지 않음 → 데이터 없음)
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
    # 점검: 정답의 [항목] 문장이 모두 데이터 안에 그대로 있는가
    bad = 0
    for r in rows:
        data = r["messages"][1]["content"]
        for line in r["messages"][2]["content"].split("\n"):
            m = re.match(r"\[(.+?)\] (.*)", line)
            if m and json.dumps(m.group(2), ensure_ascii=False)[1:-1] not in data:
                bad += 1
    print("  정답 인용 문장이 데이터에 그대로 없음:", bad)
    lens = sorted(len(r["messages"][1]["content"]) for r in rows)
    print(f"  입력 글자 수 중앙 {lens[len(lens) // 2]}, 90% {lens[int(len(lens) * .9)]}, 최대 {lens[-1]}")


if __name__ == "__main__":
    main()
