"""되묻기·다시 찾기 규칙(src/clarify.py) 평가. LLM 없이 코드만 돈다.

A. 실제 라우터 인자: e2e 2차 실행의 학습 라우터 출력(data/kaggle/e2e_run2/e2e_route_3brouter.jsonl)에서
   설명서 질문의 search_leaflet 인자를 그대로 넣어, 규칙이 얼마나 자주 되묻는지, 되물을 때 정답 제품이 후보에 있는지,
   되묻지 않았다면 기존 방식(이름으로 시작하는 기본 제품)이 맞았는지 본다.
B. 오타: A에서 정답 제품을 찾은 이름마다 한 글자의 자음·모음 하나를 바꾼 오타 3개 (seed 0).
   기존 방식(find_by_name)과 규칙을 비교: 바로 맞힘 / 틀린 제품 / 되묻기(정답이 후보에 있음·없음) / 못 찾음.
C. 성분 이름: 정답 제품의 첫 성분 이름으로 물었을 때. 기존 방식은 이름 점수로 아무 제품이나 고를 수 있다.

실행: python scripts/eval_clarify.py  → data/processed/eval_clarify.json
"""
import json
import os
import random
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from clarify import Resolver  # noqa: E402
from corpus import load_chunks  # noqa: E402
from dur import Dur  # noqa: E402
from rag import Rag  # noqa: E402


def typo(name, rng):
    """한글 한 글자의 초성·중성·종성 중 하나를 바꾼다"""
    pos = [i for i, ch in enumerate(name) if 0xAC00 <= ord(ch) <= 0xD7A3]
    if not pos:
        return None
    i = rng.choice(pos)
    code = ord(name[i]) - 0xAC00
    cho, jung, jong = code // 588, (code % 588) // 28, code % 28
    part = rng.choice(["cho", "jung"] + (["jong"] if jong else []))
    if part == "cho":
        cho = rng.choice([c for c in range(19) if c != cho])
    elif part == "jung":
        jung = rng.choice([j for j in range(21) if j != jung])
    else:
        jong = rng.choice([j for j in range(28) if j != jong])
    return name[:i] + chr(0xAC00 + cho * 588 + jung * 28 + jong) + name[i + 1:]


def main():
    rag, dur = Rag(load_chunks()), Dur()
    res = Resolver(rag, dur)
    ev = {json.loads(line)["qid"]: json.loads(line) for line in open(os.path.join(ROOT, "data", "eval", "e2e_v1.jsonl"), encoding="utf-8")}
    routes = [json.loads(line) for line in open(os.path.join(ROOT, "data", "kaggle", "e2e_run2", "e2e_route_3brouter.jsonl"), encoding="utf-8")]
    name_of = res.name_of

    # A. 실제 라우터 인자
    a, names = Counter(), {}
    for r in routes:
        q = ev[r["qid"]]
        if q["category"] != "leaflet" or not q.get("item_seq"):
            continue
        for s in r["steps"]:
            for c in s["calls"]:
                if c["name"] != "search_leaflet":
                    continue
                arg = str(c["arguments"].get("drug_name", ""))
                old_seq, _ = rag.find_by_name(arg)
                old_ok = old_seq == q["item_seq"]
                d = res.leaflet(arg)
                gold = name_of.get(q["item_seq"])
                if d["status"] == "found":
                    a[f"{d['status']}_{'맞음' if d['seq'] == q['item_seq'] else '틀림'}"] += 1
                else:
                    a[f"{d['status']}_정답{'있음' if gold in d.get('options', []) else '없음'}_기존{'맞음' if old_ok else '틀림'}"] += 1
                if old_ok:
                    names[arg] = q["item_seq"]
    a["calls"] = sum(a.values())

    # B. 오타
    rng = random.Random(0)
    b_old, b_new = Counter(), Counter()
    for arg, seq in sorted(names.items()):
        for _ in range(3):
            t = typo(arg, rng)
            if not t or t == arg:
                continue
            old_seq, m = rag.find_by_name(t)
            b_old["맞음" if old_seq == seq else "못 찾음" if old_seq is None else "틀린 제품"] += 1
            d = res.leaflet(t)
            if d["status"] == "found":  # 문자 매칭(같은 이름·포함·유일한 앞부분)으로만 바로 찾음
                b_new["바로 찾음_" + ("맞음" if d["seq"] == seq else "틀린 제품")] += 1
            elif d["status"] == "none":
                b_new["못 찾음"] += 1
            else:
                b_new[f"되묻기_정답{'있음' if name_of[seq] in d['options'] else '없음'}"] += 1

    # C. 성분 이름
    c_old, c_new = Counter(), Counter()
    seen = set()
    for seq in set(names.values()):
        mats = dur.products.get(seq, {}).get("materials") or []
        if not mats or mats[0] in seen:
            continue
        seen.add(mats[0])
        old_seq, _ = rag.find_by_name(mats[0])
        c_old["제품 하나를 골라 답함" if old_seq else "못 찾음"] += 1
        c_new[res.leaflet(mats[0])["status"]] += 1

    out = {"A_router_args": dict(a), "B_typo": {"n": sum(b_old.values()), "before": dict(b_old), "after": dict(b_new)},
           "C_ingredient": {"n": len(seen), "before": dict(c_old), "after": dict(c_new)}}
    path = os.path.join(ROOT, "data", "processed", "eval_clarify.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
