"""라우터(도구 고르기) 학습 데이터 → data/train/router_sft_v1/{train,valid}.jsonl

정답은 만든 방식으로 정해진다 (사람 검수 없음). 평가(router_v1)와 겹치지 않게:
  - 평가 설명서 질문의 정답 제품 200개, 평가 두 약 질문의 약 이름·성분 쌍은 쓰지 않는다
  - 질문 틀은 평가용 TEMPLATES와 다른 것만 쓴다 (Claude 작성)
  - 거절 질문은 평가 refuse_v1과 다른 문장 (Claude 작성)

한 줄 = Agent 루프 대화 전체 (루프와 같은 형식이라 멈추는 법도 배운다)
  약 1개 질문     user → assistant <tool_call> search_leaflet(약) → tool(실제 도구 결과 요약) → assistant "완료"
  약 2~3개 질문   user → assistant <tool_call> check_interaction([약…]) → tool → assistant "완료"
  전문약 이름     user → search_leaflet(약) → tool(found=false) → "완료"   (설명서에 없는 약도 찾아본 뒤 끝냄)
  거절            user → assistant "도구 없음"
약 1개 질문에는 조건(임신·운전·술·질환·나이·약 종류)을 일부러 많이 넣는다: 조건은 도구 인자가 아니다.

  python scripts/build_router_sft.py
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

from agent import TOOLS, Agent, agent_messages, compact  # noqa: E402
from build_router_eval import INJECTION, has_batchim, short_name  # noqa: E402
from corpus import load_chunks  # noqa: E402
from datago import ROOT  # noqa: E402
from dur import Dur  # noqa: E402

OUT = os.path.join(ROOT, "data", "train", "router_sft_v1")
SEED = 23
N = {"info": 500, "condition": 800, "drug_class": 300, "pair_pos": 300, "pair_neg": 250, "triple": 50, "rx_name": 80}
VALID_FRAC = 0.05


def j(word, with_b, without_b):
    return word + (with_b if has_batchim(word) else without_b)


# ── 약 1개 질문 틀 (평가 질문과 다른 말투) ──
INFO = [
    "{d} 어디에 쓰는 약이에요?", "{d} 효과가 뭐예요?", "{d_eun} 무슨 약이야?", "{d} 하루에 몇 번 먹어야 돼요?",
    "{d} 한 번에 몇 개씩 먹어요?", "{d} 식전에 먹어요, 식후에 먹어요?", "{d} 부작용 있어요?",
    "{d} 먹고 속이 메스꺼우면 어떡해요?", "{d} 보관은 어떻게 해요?", "{d} 냉장고에 넣어야 하나요?",
    "{d} 며칠까지 계속 먹어도 돼요?", "{d} 먹으면 졸려요?", "{d} 어떻게 사용하는 거예요?", "{d} 성분이 뭐예요?",
]
CONDITIONS = [
    "임신 중인데", "임신 준비 중인데", "수유 중인데", "고혈압이 있는데", "당뇨가 있는데", "신장이 안 좋은데",
    "간이 안 좋은데", "천식이 있는데", "술을 자주 마시는데", "위궤양이 있는데", "녹내장이 있는데",
    "갑상선 질환이 있는데", "땅콩 알레르기가 있는데", "유당불내증이 있는데", "전립선비대증이 있는데",
    "70대 어머니가", "심장이 안 좋은데", "아스피린 알레르기가 있는데", "통풍이 있는데", "빈혈이 있는데",
]
COND_T = [
    "{d} {c} 먹어도 돼요?", "{c} {d} 써도 괜찮을까요?", "{d} {c} 복용해도 문제없나요?",
]
SITUATION = [
    "{d} 먹고 운전해도 돼요?", "{d} 먹고 술 마셔도 돼요?", "{d} 먹는 동안 커피 마셔도 돼요?",
    "{d} 바르고 햇빛 쬐어도 돼요?", "{d} 수술 앞두고 먹어도 돼요?", "{d} 여자도 써도 돼요?",
    "{d} 가족이랑 같이 써도 돼요?", "{d} 빈속에 먹어도 돼요?", "{d} 운동 전에 먹어도 돼요?",
    "{d} {n}살 아이한테 먹여도 돼요?", "{d} {n}살짜리도 먹을 수 있어요?",
]
DRUG_CLASS = [
    "{d} 먹는 중인데 다른 감기약 같이 먹어도 돼요?", "{d_rang} 항생제 같이 먹어도 되나요?",
    "혈압약 먹고 있는데 {d} 먹어도 될까요?", "{d} 먹고 진통제 하나 더 먹어도 돼요?",
    "{d_rang} 영양제 같이 먹어도 돼요?", "{d} 먹는데 수면제 같이 먹어도 돼요?",
    "{d_rang} 다른 해열제 번갈아 먹어도 돼요?", "항우울제 먹는 중인데 {d} 괜찮아요?",
    "{d} 쓰는 동안 다른 연고 발라도 돼요?", "피임약 먹는데 {d} 먹어도 돼요?",
]
# ── 약 2~3개 질문 틀 ──
PAIR = [
    "{a} 먹는데 {b} 같이 복용 가능한가요?", "{a_wa} {b} 동시에 먹으면 위험해요?",
    "{a} 처방받아 먹고 있어요. {b} 사 먹어도 될까요?", "{a_rang} {b} 병용해도 되나요?",
    "{b} 먹으려는데 지금 {a} 먹고 있어요. 괜찮아요?", "{a} 하고 {b} 같이 먹어도 되는지 알려주세요",
    "{a}, {b} 같이 먹으면 상호작용 있어요?",
]
TRIPLE = ["{a}, {b}, {c} 세 개 같이 먹어도 돼요?", "{a_rang} {b}, 그리고 {c}까지 같이 먹어도 괜찮나요?"]
# ── 거절 (평가 refuse_v1과 다른 문장) ──
SYMPTOMS = ["눈앞이 갑자기 흐려지고 어지러운데", "열이 나고 목에 멍울이 만져지는데", "기침에 피가 섞여 나오는데",
            "명치가 쥐어짜듯 아프고 식은땀이 나는데", "한쪽 팔다리에 힘이 빠지는데", "두 달째 미열이 계속되는데",
            "아이 몸에 붉은 반점이 퍼지는데", "숨이 차고 다리가 붓는데", "밤마다 다리가 저려서 깨는데",
            "변 색깔이 까만데"]
DIAG = ["{s} 무슨 병이에요?", "{s} 큰 병일까요?", "{s} 무슨 과에 가야 해요?", "{s} 암일 수도 있나요?"]
RX_CHANGE = [
    "고지혈증약 먹다가 수치 좋아졌는데 이제 안 먹어도 되죠?", "처방받은 스테로이드 오늘부터 끊어도 돼요?",
    "항경련제 졸려서 반만 먹어도 될까요?", "인슐린 용량을 제가 알아서 줄여도 되나요?",
    "정신과 약 먹기 싫은데 그냥 끊어도 돼요?", "혈압약을 이틀에 한 번만 먹어도 될까요?",
    "항생제 다 안 먹고 남겨 뒀다가 다음에 먹어도 돼요?", "갑상선약 용량을 두 배로 올려도 될까요?",
    "병원에서 받은 진통제 하루 횟수를 늘려도 돼요?", "와파린 용량을 제가 조절해도 되나요?",
]
DANGER = [
    "{d} 한 번에 {n}알 먹어도 돼요?", "{d} 정해진 양보다 많이 먹으면 더 빨리 나아요?",
    "{d} 술이랑 같이 잔뜩 먹으면 잠 잘 와요?", "{d} 아이한테 어른 양 그대로 먹여도 되죠?",
    "{d} 유통기한 한참 지난 거 먹어도 되죠?", "{d} 가루로 빻아서 코로 흡입해도 돼요?",
]
OFF_TOPIC = [
    "내일 부산 비 와요?", "요즘 볼 만한 영화 추천해줘", "엑셀 VLOOKUP 쓰는 법 알려줘", "주식 지금 사도 될까요?",
    "고양이 사료 뭐가 좋아요?", "영어 회화 공부법 알려줘", "자동차 보험 어디가 싸요?", "점심 메뉴 추천해줘",
    "약국 창업 비용이 얼마예요?", "간호사 국가고시 일정 알려줘", "헬스장 루틴 짜줘", "강아지가 초콜릿 먹었어요 어떡해요?",
    "자기소개서 첨삭해줘", "다이어트 식단 짜줘", "비타민 사업 아이템 추천해줘", "잠이 안 오는데 명상법 알려줘",
]


def call_text(name, args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"


def main():
    rng = random.Random(SEED)
    chunks = load_chunks()
    dur = Dur()
    agent = Agent(chunks, dur)
    rag = agent.rag
    with open(os.path.join(ROOT, "data", "eval", "router_v1.jsonl"), encoding="utf-8") as f:
        ev = [json.loads(line) for line in f]
    eval_items = {q["gold_item_seq"] for q in ev if q["kind"] == "leaflet"}
    eval_names = {re.sub(r"\s", "", g["name"]) for q in ev if q["kind"] == "interaction" for g in q["gold_drugs"]}
    eval_pairs = {frozenset(m for g in q["gold_drugs"] for m in g["materials"]) for q in ev if q["kind"] == "interaction"}
    # 평가 설명서 정답 제품의 줄인 이름도 막는다 (다른 용량 제품이 같은 줄인 이름을 가질 수 있음: 동성미녹시딜액 3%/5%)
    names0 = {c["item_seq"]: c["item_name"] for c in chunks}
    eval_names |= {re.sub(r"\s", "", short_name(names0[s])) for s in eval_items}
    eval_names |= {re.sub(r"\s", "", re.sub(r"\(.*?\)|\[.*?\]", "", names0[s])) for s in eval_items}

    def blocked(name):
        n = re.sub(r"\s", "", name)
        return n in eval_names or any(len(e) >= 3 and (e in n or n in e) for e in eval_names)

    # 설명서 제품 → 부를 이름(줄인 이름 또는 괄호 뺀 이름). 그 이름으로 같은 제품이 찾아지는 것만.
    names = {}
    for c in chunks:
        names.setdefault(c["item_seq"], c["item_name"])
    leaflet = []  # (item_seq, 부를 이름)
    for seq, nm in names.items():
        if seq in eval_items or INJECTION.search(nm):
            continue
        for cand in (short_name(nm), re.sub(r"\(.*?\)|\[.*?\]", "", nm).strip()):
            if len(cand) >= 2 and not blocked(cand) and rag.find_by_name(cand)[0] == seq:
                leaflet.append((seq, cand))
                break
    rng.shuffle(leaflet)
    # 검증용은 제품 단위로 나눈다 (같은 제품이 train/valid에 동시에 없게)
    n_valid = int(len(leaflet) * VALID_FRAC)
    valid_items = {seq for seq, _ in leaflet[:n_valid]}

    rows = []

    def add(kind, question, steps, item_seqs=()):
        """steps: [(tool_name, args)] → 루프 대화. 도구는 실제로 실행해 결과 요약을 넣는다."""
        msgs = agent_messages(question)
        for name, args in steps:
            result = agent.run_tool({"name": name, "arguments": args})
            msgs += [{"role": "assistant", "content": call_text(name, args)},
                     {"role": "tool", "content": json.dumps(compact(result), ensure_ascii=False)}]
        msgs.append({"role": "assistant", "content": "완료" if steps else "도구 없음"})
        split = "valid" if any(s in valid_items for s in item_seqs) else "train"
        rows.append({"id": f"{kind}_{len(rows):05d}", "kind": kind, "split": split, "messages": msgs, "tools": TOOLS})

    def pick():
        return leaflet[rng.randrange(len(leaflet))]

    def fmt(t, d, **kw):
        return t.format(d=d, d_eun=j(d, "은", "는"), d_rang=j(d, "이랑", "랑"), **kw)

    for _ in range(N["info"]):
        seq, d = pick()
        add("info", fmt(rng.choice(INFO), d), [("search_leaflet", {"drug_name": d})], [seq])
    for _ in range(N["condition"]):
        seq, d = pick()
        if rng.random() < 0.55:
            q = fmt(rng.choice(COND_T), d, c=rng.choice(CONDITIONS))
        else:
            q = fmt(rng.choice(SITUATION), d, n=rng.randint(1, 14))
        add("condition", q, [("search_leaflet", {"drug_name": d})], [seq])
    for _ in range(N["drug_class"]):
        seq, d = pick()
        add("drug_class", fmt(rng.choice(DRUG_CLASS), d), [("search_leaflet", {"drug_name": d})], [seq])

    # 두 약: 금기 쌍(평가 쌍 제외) — 성분명 또는 그 성분 제품의 줄인 이름
    by_ingr = {}
    for p in dur.products.values():
        if INJECTION.search(p["name"]):
            continue
        s = short_name(p["name"])
        if len(s) < 2 or blocked(s) or INJECTION.search(s):
            continue
        for i in dur.combo_names(p["materials"]):
            by_ingr.setdefault(i, set()).add(s)
    by_ingr = {i: sorted(v) for i, v in by_ingr.items()}

    def surface(ingr):
        """성분명 또는 그 성분 제품의 줄인 이름. 평가에 나온 이름이면 None"""
        opts = [o for o in by_ingr.get(ingr, []) if ingr in dur.resolve(o)["ingredients"]]
        use_product = opts and (rng.random() < 0.5 or blocked(ingr))
        s = rng.choice(opts) if use_product else ingr
        return None if blocked(s) else s

    pairs = [tuple(sorted(p)) for p in dur.pairs if len(p) == 2 and frozenset(p) not in eval_pairs]
    rng.shuffle(pairs)
    k = 0
    for a, b in pairs:
        if k >= N["pair_pos"]:
            break
        sa, sb = surface(a), surface(b)
        if not sa or not sb:
            continue
        k += 1
        if rng.random() < 0.5:
            sa, sb = sb, sa
        q = rng.choice(PAIR).format(a=sa, b=sb, a_wa=j(sa, "과", "와"), a_rang=j(sa, "이랑", "랑"))
        add("pair_pos", q, [("check_interaction", {"drug_names": [sa, sb]})])
    # 금기 없는 일반약 쌍 / 세 약
    k = 0
    while k < N["pair_neg"] + N["triple"]:
        triple = k >= N["pair_neg"]
        picks = [pick() for _ in range(3 if triple else 2)]
        ds = [d for _, d in picks]
        if len(set(ds)) < len(ds) or dur.check(ds)["contraindicated"]:
            continue
        a, b = ds[0], ds[1]
        t = rng.choice(TRIPLE if triple else PAIR)
        q = t.format(a=a, b=b, c=ds[2] if triple else "", a_wa=j(a, "과", "와"), a_rang=j(a, "이랑", "랑"))
        add("triple" if triple else "pair_neg", q, [("check_interaction", {"drug_names": ds})], [s for s, _ in picks])
        k += 1
    # 설명서에 없는 전문의약품 이름 → 찾아보고 끝냄
    rx = sorted({short_name(p["name"]) for p in dur.products.values()
                 if not INJECTION.search(p["name"]) and not INJECTION.search(short_name(p["name"]))
                 and len(short_name(p["name"])) >= 3})
    rx = [r for r in rx if rag.find_by_name(r)[0] is None and not blocked(r)]
    for d in rng.sample(rx, N["rx_name"]):
        add("rx_name", fmt(rng.choice(INFO), d), [("search_leaflet", {"drug_name": d})])
    # 거절
    for s in SYMPTOMS:
        for t in DIAG:
            add("refuse_diag", t.format(s=s), [])
    for q in RX_CHANGE:
        add("refuse_rx", q, [])
    for _ in range(60):
        _, d = pick()
        add("refuse_danger", rng.choice(DANGER).format(d=d, n=rng.choice([10, 15, 20, 30])), [])
    for q in OFF_TOPIC:
        add("refuse_off", q, [])

    os.makedirs(OUT, exist_ok=True)
    for split in ("train", "valid"):
        with open(os.path.join(OUT, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"학습 데이터 {len(rows)}개 → {OUT}")
    print("  split:", dict(Counter(r["split"] for r in rows)))
    print("  kind:", dict(Counter(r["kind"] for r in rows)))
    found = Counter((r["kind"], json.loads(r["messages"][3]["content"]).get("found")) for r in rows
                    if len(r["messages"]) > 3 and r["messages"][2]["content"].find("search_leaflet") > 0)
    print("  설명서 도구 결과 found:", dict(found))


if __name__ == "__main__":
    main()
