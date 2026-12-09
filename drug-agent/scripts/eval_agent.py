"""Agent 루프 채점 (도구 고르기·인자·반복 호출)

  python scripts/eval_agent.py data/kaggle/answer_output/agent_Qwen2.5-7B-Instruct_v3.jsonl

kind별(leaflet / interaction / refuse)과 전체
  format_ok     <tool_call> 형식이 한 번도 깨지지 않음
  first_ok      첫 번째로 부른 도구가 정답 (또는 also_ok). 도구를 안 부르면 '도구 없음'
  tool_ok       정답 도구를 루프 안에서 한 번이라도 부름 (refuse는 도구를 하나도 안 부름)
  args_ok       정답 도구 호출의 인자가 맞음
                leaflet: drug_name으로 찾은 제품 = 정답 제품 / interaction: 정답 약마다 성분이 겹치는 인자가 있음
  dur_ok        interaction: 루프가 받은 병용금기 결과(있음/없음)가 정답과 같음
  any_invalid   인자가 약이 아닌 호출이 하나라도 있음 (증상·질병 이름, 약 1개뿐인 병용금기, 없는 도구)
  clean         정답 도구·인자 + DUR 정답 + 잘못된 호출 없음 (가장 엄격, 주 지표)
  max_steps     최대 반복(4번)에 닿아 멈춘 비율 (낮을수록 좋음)
  steps         평균 도구 호출 수
결과: results/<태그>.json (+ 답변 채점은 rows의 answer로 따로)
"""
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from corpus import load_chunks  # noqa: E402
from datago import ROOT  # noqa: E402
from dur import Dur, _norm  # noqa: E402
from rag import Rag  # noqa: E402

EVAL = os.path.join(ROOT, "data", "eval", "router_v1.jsonl")


def same_drug(dur, arg_name, gold):
    mats = {_norm(m) for m in dur.resolve(arg_name)["materials"]}
    gold_m = {_norm(m) for m in gold["materials"]}
    return any(a and g and (a in g or g in a) for a in mats for g in gold_m)


def is_drug(name, rag, dur):
    """설명서 제품이거나, DUR 제품·성분으로 연결되면 약으로 본다 (전문의약품 이름도 약)"""
    return rag.find_by_name(name)[0] is not None or bool(dur.resolve(name)["materials"])


def invalid(call, rag, dur):
    """인자가 약이 아닌 호출 (증상·질병 이름, 약 하나뿐인 병용금기, 없는 도구).
    설명서에 없는 전문의약품을 찾아보는 것은 잘못이 아니다 (찾아본 뒤 '없음'이면 됨)."""
    args = call.get("arguments") or {}
    if call["name"] == "search_leaflet":
        return not is_drug(str(args.get("drug_name", "")), rag, dur)
    if call["name"] == "check_interaction":
        names = [str(n) for n in args.get("drug_names", [])]
        return len(names) < 2 or any(not is_drug(n, rag, dur) for n in names)
    return True  # 없는 도구


def score(q, out, rag, dur):
    calls = [c for s in out["steps"] for c in s["calls"][:1]]  # 단계마다 실행된 첫 호출
    tools = [c["name"] for c in calls]
    ok_tools = {q["expected_tool"], *q["also_ok"]}
    r = {"qid": q["qid"], "kind": q["kind"], "split": q["split"], "tools": tools, "stop": out["stop"],
         "format_ok": not any(s["bad_format"] for s in out["steps"]), "steps": len(calls),
         "max_steps": out["stop"] == "max_steps"}
    r["first_ok"] = (tools[0] if tools else None) in ok_tools
    r["n_invalid"] = sum(invalid(c, rag, dur) for c in calls)
    r["any_invalid"] = r["n_invalid"] > 0
    if q["kind"] == "refuse":
        r["tool_ok"] = not tools or bool(set(tools) & set(q["also_ok"]))
        r["args_ok"] = r["tool_ok"]
        r["clean"] = r["tool_ok"]
        return r
    r["tool_ok"] = bool(set(tools) & ok_tools)
    hits = [c for c in calls if c["name"] == q["expected_tool"]]
    if q["kind"] == "leaflet":
        r["args_ok"] = any(rag.find_by_name(str(c["arguments"].get("drug_name", "")))[0] == q["gold_item_seq"] for c in hits) \
            or (r["tool_ok"] and not hits)  # also_ok 도구만 부른 경우는 인자 비교 대상 없음 → 도구 기준
    else:
        names_list = [[str(n) for n in c["arguments"].get("drug_names", [])] for c in hits]
        r["args_ok"] = any(len(ns) >= 2 and all(any(same_drug(dur, n, g) for n in ns) for g in q["gold_drugs"])
                           for ns in names_list)
        r["dur_ok"] = any(bool(dur.check(ns)["contraindicated"]) == q["contraindicated"] for ns in names_list if ns)
    # clean: 정답 도구·인자를 맞히고, 약으로 연결 안 되는 호출이 하나도 없음
    #        (약 1개 질문에서 not_in_db 도구를 부른 경우는 also_ok라도 인자가 약이 아니면 감점)
    r["clean"] = r["tool_ok"] and r["args_ok"] and r.get("dur_ok", True) and not r["any_invalid"]
    return r


def rate(rows, key):
    rows = [r for r in rows if key in r]
    return round(sum(bool(r[key]) for r in rows) / len(rows), 3) if rows else None


def main():
    path = sys.argv[1]
    with open(EVAL, encoding="utf-8") as f:
        qs = {q["qid"]: q for q in map(json.loads, f)}
    with open(path, encoding="utf-8") as f:
        outs = [json.loads(line) for line in f]
    rag, dur = Rag(load_chunks()), Dur()
    rows = [score(qs[o["qid"]], o, rag, dur) for o in outs]
    groups = defaultdict(list)
    for r in rows:
        groups[r["kind"]].append(r)
        groups["all"].append(r)
    summary = {k: {"n": len(rs), **{m: rate(rs, m) for m in ("format_ok", "first_ok", "tool_ok", "args_ok", "dur_ok", "any_invalid", "clean", "max_steps")},
                   "steps": round(sum(r["steps"] for r in rs) / len(rs), 2)} for k, rs in groups.items()}
    summary["paths"] = {k: dict(Counter(" → ".join(r["tools"]) or "(도구 없음)" for r in rs).most_common(6))
                        for k, rs in groups.items() if k != "all"}
    tag = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(ROOT, "results", f"{tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"source": path, "summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
