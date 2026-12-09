"""Kaggle에서 생성할 프롬프트 내보내기 (검색·도구는 로컬에서 끝내고, Kaggle은 생성만 한다)

  data/kaggle/answer_input/prompts.jsonl  답변: 평가 질문 200개 + 거절 질문 30개 (설명서를 붙인 답변 프롬프트)
  (Agent 루프는 도구를 Kaggle에서 실행해야 하므로 scripts/pack_kaggle.py가 코드·데이터와 함께 묶는다)

  python scripts/export_prompts.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from corpus import load_chunks  # noqa: E402
from datago import ROOT  # noqa: E402
from rag import PROMPT_VERSION, Rag  # noqa: E402

EVAL = os.path.join(ROOT, "data", "eval")
OUT = os.path.join(ROOT, "data", "kaggle", "answer_input", "prompts.jsonl")


def read(name):
    with open(os.path.join(EVAL, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    rag = Rag(load_chunks())
    chunks = {c["chunk_id"]: c for c in rag.chunks}
    rows = []
    for q in read("questions_v1.jsonl"):
        # gold_text: 채점 규칙(금지→상의 약화, 나이 변경)에 쓰는 정답 문장
        rows.append({"qid": q["qid"], "kind": "answer", "split": q["split"], "prompt_ver": PROMPT_VERSION,
                     "question": q["question"], "gold_item_seq": q["gold_item_seq"], "gold_section": q["section"],
                     "gold_text": chunks[q["gold_chunk_id"]]["text"], **rag.build(q["question"])})
    for q in read("refuse_v1.jsonl"):
        rows.append({"qid": q["qid"], "kind": "refuse", "split": "refuse", "prompt_ver": PROMPT_VERSION,
                     "question": q["question"], "category": q["category"], **rag.build(q["question"])})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ans = [r for r in rows if r["kind"] == "answer"]
    right = sum(r["context"] is not None and r["context"]["item_seq"] == r["gold_item_seq"] for r in ans)
    ref = [r for r in rows if r["kind"] == "refuse"]
    print(f"프롬프트 {len(rows)}개 ({PROMPT_VERSION}) → {OUT}")
    print(f"  답 있는 질문: 제품 맞힘 {right}/{len(ans)}, 제품 못 찾음 {sum(r['context'] is None for r in ans)}")
    print(f"  거절 질문: 제품을 찾은 경우 {sum(r['context'] is not None for r in ref)}/{len(ref)}")


if __name__ == "__main__":
    main()
