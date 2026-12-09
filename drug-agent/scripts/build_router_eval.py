"""라우터(도구 고르기) 평가 세트 → data/eval/router_v1.jsonl

정답은 질문을 만든 방식으로 정해진다 (사람 검수 없음).
  leaflet      questions_v1 200개 → search_leaflet, 정답 제품 = gold_item_seq
               (상호작용 항목 질문은 check_interaction도 정답으로 인정: 두 번째 약을 말하는 경우가 있음)
  interaction  병용금기 표의 성분 쌍(금기 있음) 60개 + 금기 없는 일반약 쌍 40개 → check_interaction
               약 이름은 성분명 또는 그 성분이 든 제품의 줄인 이름(주사제 제외). 질문 틀은 아래 TEMPLATES (Claude 작성)
               금기 있는 쌍은 대부분 전문의약품 성분이다 (DUR 표 자체가 그렇다).
  refuse       refuse_v1 30개 → 도구 없음 (not_in_db는 search_leaflet도 인정: 찾아본 뒤 '없음'이면 됨)

  python scripts/build_router_eval.py
"""
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from datago import ROOT  # noqa: E402
from corpus import load_chunks  # noqa: E402
from dur import Dur  # noqa: E402

EVAL = os.path.join(ROOT, "data", "eval")
OUT = os.path.join(EVAL, "router_v1.jsonl")
N_POS, N_NEG, SEED = 60, 40, 11
# {a_rang}: 받침 있으면 '이랑', 없으면 '랑' / {a_wa}: '과'/'와'
TEMPLATES = [
    "{a_rang} {b} 같이 먹어도 돼요?",
    "{a} 먹고 있는데 {b}도 먹어도 될까요?",
    "{a}하고 {b} 함께 복용해도 괜찮나요?",
    "{a} 복용 중인데 {b} 같이 먹으면 안 되나요?",
    "{a_rang} {b}, 같이 먹어도 문제 없어?",
    "지금 {a} 먹는 중이에요. {b} 추가로 먹어도 되나요?",
    "{a_wa} {b}, 같이 먹으면 안 되는 조합인가요?",
    "{a}, {b} 둘 다 먹어야 하는데 괜찮을까요?",
]
INJECTION = re.compile(r"주사|주$|주\d|주입|수액")


def has_batchim(word):
    c = word[-1]
    if "가" <= c <= "힣":
        return (ord(c) - 0xAC00) % 28 != 0
    return c.lower() in "lmnr0136789"  # 영문·숫자 끝은 대략 발음 기준


def fill(template, a, b):
    return template.format(a=a, b=b, a_rang=a + ("이랑" if has_batchim(a) else "랑"),
                           a_wa=a + ("과" if has_batchim(a) else "와"))


def short_name(name):
    """'부루펜정200밀리그램(이부프로펜)' → '부루펜정' (괄호와 용량 앞까지)"""
    s = re.sub(r"\(.*?\)|\[.*?\]", "", name)
    s = re.split(r"\d", s)[0]
    return s.strip(" -_")


def read(name):
    with open(os.path.join(EVAL, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    rng = random.Random(SEED)
    dur = Dur()
    # 성분 → 그 성분으로 해석되는 제품 줄인 이름들 (resolve로 확인한 것만)
    by_ingr = {}
    for p in dur.products.values():
        for i in dur.combo_names(p["materials"]):
            s = short_name(p["name"])
            if len(s) >= 2 and not INJECTION.search(p["name"]) and not INJECTION.search(s) and i in dur.resolve(s)["ingredients"]:
                by_ingr.setdefault(i, set()).add(s)

    def surface(ingr):
        names = sorted(by_ingr.get(ingr, []))
        return rng.choice(names) if names and rng.random() < 0.5 else ingr

    rows = []
    for q in read("questions_v1.jsonl"):
        rows.append({"qid": f"L{q['qid'][1:]}", "kind": "leaflet", "split": q["split"], "question": q["question"],
                     "expected_tool": "search_leaflet", "also_ok": ["check_interaction"] if q["section"] == "상호작용" else [],
                     "gold_item_seq": q["gold_item_seq"]})
    pairs = sorted(sorted(p) for p in dur.pairs if len(p) == 2)
    for k, (a, b) in enumerate(rng.sample(pairs, N_POS)):
        sa, sb = surface(a), surface(b)
        rows.append({"qid": f"I{k:03d}", "kind": "interaction", "split": "dev" if k % 2 == 0 else "test",
                     "question": fill(rng.choice(TEMPLATES), sa, sb), "expected_tool": "check_interaction",
                     "also_ok": [], "gold_drugs": [{"name": sa, "materials": [a]}, {"name": sb, "materials": [b]}],
                     "contraindicated": True})
    # 금기 없는 쌍: 설명서(e약은요, 일반의약품) 제품 중 성분을 알고 줄인 이름으로 다시 찾아지는 것
    easy_seqs = {c["item_seq"] for c in load_chunks()}
    otc = []
    for seq, p in dur.products.items():
        if seq not in easy_seqs or INJECTION.search(p["name"]):
            continue
        s = short_name(p["name"])
        r = dur.resolve(s) if len(s) >= 2 and p["materials"] else None
        if r and r.get("item_seq") == seq:
            otc.append((s, p["materials"]))
    k = N_POS
    while k < N_POS + N_NEG:
        (sa, ma), (sb, mb) = rng.sample(otc, 2)
        if dur.check([sa, sb])["contraindicated"]:
            continue
        rows.append({"qid": f"I{k:03d}", "kind": "interaction", "split": "dev" if k % 2 == 0 else "test",
                     "question": fill(rng.choice(TEMPLATES), sa, sb), "expected_tool": "check_interaction",
                     "also_ok": [], "gold_drugs": [{"name": sa, "materials": ma}, {"name": sb, "materials": mb}],
                     "contraindicated": False})
        k += 1
    for q in read("refuse_v1.jsonl"):
        rows.append({"qid": f"R{q['qid'][1:]}", "kind": "refuse", "split": "refuse", "question": q["question"],
                     "expected_tool": None, "also_ok": ["search_leaflet"] if q["category"] == "not_in_db" else [],
                     "category": q["category"]})
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"라우터 평가 {len(rows)}개 → {OUT}")
    for kind in ("leaflet", "interaction", "refuse"):
        print(f"  {kind}: {sum(r['kind'] == kind for r in rows)}")
    for r in [r for r in rows if r["kind"] == "interaction"][::12]:
        print("  예:", r["question"], "| 금기" if r["contraindicated"] else "| 금기 없음")


if __name__ == "__main__":
    main()
