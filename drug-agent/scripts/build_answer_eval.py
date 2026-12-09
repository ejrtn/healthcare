"""답변 모델 평가 세트 → data/eval/answer_v1.jsonl

라우터 평가와 같은 질문 330개. 도구 결과는 '정답 도구를 불렀을 때'로 고정해서 답변 모델만 비교한다.
  설명서 질문 200 (L)  search_leaflet(정답 제품) 결과   + 정답 항목·문장 (questions_v1)
  두 약 질문 100 (I)   check_interaction(정답 두 약) 결과 + 금기 여부
  거절 질문 30 (R)     도구 없음 → 데이터 "없음"
입력 형식은 실제 서비스와 같은 Agent.answer_messages(질문, 결과).

  python scripts/build_answer_eval.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from agent import Agent  # noqa: E402
from corpus import load_chunks  # noqa: E402
from datago import ROOT  # noqa: E402
from dur import Dur  # noqa: E402

OUT = os.path.join(ROOT, "data", "eval", "answer_v1.jsonl")


def main():
    chunks = load_chunks()
    agent = Agent(chunks, Dur())
    text = {c["chunk_id"]: c["text"] for c in chunks}
    read = lambda n: [json.loads(line) for line in open(os.path.join(ROOT, "data", "eval", n), encoding="utf-8")]  # noqa: E731
    gold = {q["question"]: q for q in read("questions_v1.jsonl")}
    rows = []
    for q in read("router_v1.jsonl"):
        r = {"qid": q["qid"], "kind": q["kind"], "split": q["split"], "question": q["question"]}
        if q["kind"] == "leaflet":
            g = gold[q["question"]]
            ctx = agent.rag.context(q["gold_item_seq"])
            results = [{"tool": "search_leaflet", "drug_name": ctx["item_name"], "leaflet": ctx}]
            r.update(gold_section=g["section"], gold_text=text[g["gold_chunk_id"]], item_name=ctx["item_name"])
        elif q["kind"] == "interaction":
            names = [d["name"] for d in q["gold_drugs"]]
            results = [{"tool": "check_interaction", **agent.dur.check(names)}]
            r.update(contraindicated=q["contraindicated"],
                     data_contraindicated=bool(results[0]["contraindicated"]))
        else:
            results = []
        r["messages"] = Agent.answer_messages(q["question"], results)
        rows.append(r)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    inter = [r for r in rows if r["kind"] == "interaction"]
    print(f"{len(rows)}개 → {OUT}")
    print("  두 약: 평가 금기 표시와 실제 도구 결과 일치",
          sum(r["contraindicated"] == r["data_contraindicated"] for r in inter), "/", len(inter))


if __name__ == "__main__":
    main()
