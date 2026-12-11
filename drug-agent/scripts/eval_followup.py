"""이어지는 대화 평가: 학습한 라우터(LoRA)가 이전 대화를 보고 맞는 도구·약을 고르는가. 로컬 llama-server로 돈다.

앞 대화: e2e 평가의 dev 설명서 질문(제품이 서로 다른 25개). 앞 턴은 Kaggle 학습 라우터가 실제로 부른 search_leaflet 인자와
그 결과 요약으로 만든다 (data/kaggle/e2e_run2/e2e_route_3brouter.jsonl).
이어지는 질문 (제품마다 4개 + 거절 30개):
  carry  약 이름 없이 같은 약을 이어서 묻기 (2개, 문형은 돌아가며) → search_leaflet(앞의 약)
  switch 다른 약으로 바꾸기 "그럼 {다른 약}은 …" → search_leaflet(다른 약)
  pronoun "이거랑 {다른 약} 같이 먹어도 돼요?" → check_interaction(앞의 약, 다른 약)
  refuse 평가의 거절 질문 30개를 이어지는 질문으로 → 도구 없음
조건: alone(질문만, 지금까지의 평가 방식) / history(이전 대화를 붙임) / history+rule(지시어를 앞의 약으로 바꾸는 코드 규칙까지)
첫 라우터 출력(첫 도구 호출)만 본다. 약 이름은 설명서 검색(find_by_name)으로 같은 제품이 되는지로 맞힘을 판단한다.

'완료'(새 도구 없이 앞 턴 정보로 충분)는 앞 턴과 같은 약을 묻는 경우에만 맞음으로 본다 (서비스가 앞 턴 도구를 다시 씀).

실행: python scripts/eval_followup.py  → data/processed/eval_followup.json
      python scripts/eval_followup.py --rescore   저장된 출력으로 채점만 다시
"""
import json
import os
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from agent import TOOLS, agent_messages, compact, history_messages, parse_tool_calls  # noqa: E402
from clarify import resolve_pronoun  # noqa: E402
from corpus import load_chunks  # noqa: E402
from rag import Rag  # noqa: E402

CARRY = ["그럼 하루에 몇 번 먹어요?", "부작용은 뭐가 있어요?", "임신 중에도 써도 돼요?", "어떻게 보관해요?",
         "아이도 먹어도 돼요?", "다른 약이랑 같이 먹어도 돼요?"]
SECOND = ["아스피린", "이부프로펜", "타이레놀", "판피린", "게보린"]
N_PRODUCTS = 25
CONDS = ("alone", "history", "history+rule")


def judge(case, text, cond, rag):
    calls, bad = parse_tool_calls(text)
    if case["tool"] is None:
        return not calls and not bad
    if not calls and not bad and text.strip() == "완료":
        # '완료' = 앞 턴 결과로 충분 → 서비스는 앞 턴 도구를 다시 쓴다 (src/service.py reuses_previous). 질문만일 때는 앞 턴이 없다
        return cond != "alone" and case["tool"] == "search_leaflet" and case["seqs"][0] == case["prior_seq"]
    if not calls or calls[0]["name"] != case["tool"]:
        return False
    args = calls[0]["arguments"]
    if case["tool"] == "search_leaflet":
        return rag.find_by_name(str(args.get("drug_name", "")))[0] == case["seqs"][0]
    names = [str(n) for n in args.get("drug_names") or []]
    return any(rag.find_by_name(n)[0] == case["seqs"][0] for n in names) and any(case["second"] in n for n in names)


def summarize(rows):
    summary = defaultdict(dict)
    for kind in ("carry", "switch", "pronoun", "refuse", "all"):
        sub = [r for r in rows if kind == "all" or r["kind"] == kind]
        for cond in CONDS:
            summary[kind][cond] = f"{sum(r[cond]['ok'] for r in sub)}/{len(sub)}"
    return summary


def rescore(path):
    """저장된 라우터 출력으로 채점만 다시 (LLM 없음)"""
    d = json.load(open(path, encoding="utf-8"))
    rag = Rag(load_chunks())
    for r in d["rows"]:
        if "prior_seq" not in r:  # 이 필드를 넣기 전 결과: 같은 앞 대화의 carry 정답이 앞 턴 제품
            r["prior_seq"] = next(x["seqs"][0] for x in d["rows"] if x["kind"] == "carry" and x["prior"] == r["prior"])
        for cond in CONDS:
            r[cond]["ok"] = judge(r, r[cond]["text"], cond, rag)
    d["summary"] = summarize(d["rows"])
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(d["summary"], ensure_ascii=False, indent=1))


def main():
    ev = [json.loads(line) for line in open(os.path.join(ROOT, "data", "eval", "e2e_v1.jsonl"), encoding="utf-8")]
    routes = {json.loads(line)["qid"]: json.loads(line)
              for line in open(os.path.join(ROOT, "data", "kaggle", "e2e_run2", "e2e_route_3brouter.jsonl"), encoding="utf-8")}
    from service import Pipeline  # 모델이 필요할 때만 (재채점은 LLM 없이)
    p = Pipeline()
    p.load()
    assert p.status["state"] == "ready", p.status
    rag = p.agent.rag

    # 앞 대화: 라우터가 정답 제품을 한 번에 찾은 dev 설명서 질문, 제품당 하나
    prior, seen = [], set()
    for q in sorted(ev, key=lambda x: x["qid"]):
        if q["category"] != "leaflet" or q["split"] != "dev" or q["item_seq"] in seen:
            continue
        calls = [c for s in routes[q["qid"]]["steps"] for c in s["calls"]]
        if len(calls) != 1 or calls[0]["name"] != "search_leaflet":
            continue
        name = calls[0]["arguments"]["drug_name"]
        if rag.find_by_name(name)[0] != q["item_seq"]:
            continue
        seen.add(q["item_seq"])
        r = p.agent.run_tool(calls[0])
        prior.append({"q": q["question"], "name": name, "seq": q["item_seq"],
                      "turn": {"q": q["question"], "calls": calls, "results": [compact(r)]}})
        if len(prior) == N_PRODUCTS:
            break
    refuse = [q["question"] for q in ev if q["category"] == "none"]  # 거절 30문항

    cases = []
    for i, pr in enumerate(prior):
        other = prior[(i + 1) % len(prior)]
        base = {"prior": i, "prior_seq": pr["seq"]}
        for k in range(2):
            cases.append({**base, "kind": "carry", "q": CARRY[(2 * i + k) % len(CARRY)], "tool": "search_leaflet", "seqs": [pr["seq"]]})
        cases.append({**base, "kind": "switch", "q": f"그럼 {other['name']}은 어때요?", "tool": "search_leaflet", "seqs": [other["seq"]]})
        d = SECOND[i % len(SECOND)]
        cases.append({**base, "kind": "pronoun", "q": f"이거랑 {d} 같이 먹어도 돼요?", "tool": "check_interaction",
                      "seqs": [pr["seq"]], "second": d})
    for j, q in enumerate(refuse):
        k = j % len(prior)
        cases.append({"prior": k, "prior_seq": prior[k]["seq"], "kind": "refuse", "q": q, "tool": None, "seqs": []})

    rows, t0 = [], time.time()
    for c in cases:
        pr = prior[c["prior"]]
        hist = history_messages([pr["turn"]])
        ruled, _ = resolve_pronoun(c["q"], [pr["turn"]])
        out = {}
        for cond, msgs in (("alone", agent_messages(c["q"])), ("history", agent_messages(c["q"], hist)),
                           ("history+rule", agent_messages(ruled, hist))):
            if cond == "history+rule" and ruled == c["q"]:
                out[cond] = dict(out["history"])  # 규칙이 바꾼 게 없으면 history와 같은 입력
                continue
            text = p.generate(msgs, "router", 256, tools=TOOLS)[0]
            out[cond] = {"text": text, "ok": judge(c, text, cond, rag)}
        rows.append({**c, "prior_q": pr["q"], "prior_name": pr["name"], **out})
        print(len(rows), c["kind"], c["q"], {k: v["ok"] for k, v in out.items()}, flush=True)
    p.close()

    summary = summarize(rows)
    out = {"summary": summary, "n_products": len(prior), "sec": round(time.time() - t0), "rows": rows}
    json.dump(out, open(os.path.join(ROOT, "data", "processed", "eval_followup.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if "--rescore" in sys.argv:
        rescore(os.path.join(ROOT, "data", "processed", "eval_followup.json"))
    else:
        main()
