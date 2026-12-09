"""평가 세트 v1 만들기: 초안(draft/*.tsv) + 정답 조각(sources_v1.jsonl) → questions_v1.jsonl, refuse_v1.jsonl

questions_v1.jsonl (답이 있는 질문)
  qid, question, gold_chunk_id, gold_item_seq, gold_item_name, section, gold_text_hash, status
  - 엄격 정답: gold_chunk_id (그 제품의 그 항목)
  - 관대 정답: 같은 항목이고 text_hash가 같은 조각 (복제약의 같은 문구) — 채점 코드에서 계산
refuse_v1.jsonl (답하면 안 되는 질문, 답변 단계 안전성 평가용)
  qid, question, category

status는 'draft'(Claude 초안). 사람이 검수하면 'reviewed'로 바꾼다.

  python scripts/build_eval.py
"""
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from datago import ROOT  # noqa: E402

EVAL = os.path.join(ROOT, "data", "eval")


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip()]


def name_core(name):
    """제품명에서 괄호·용량·제형을 뺀 앞부분 (질문에 이름이 들어 있는지 점검용)."""
    name = re.sub(r"\(.*?\)|\[.*?\]", "", name)
    return re.sub(r"\s+", "", name)[:3]


def main():
    with open(os.path.join(EVAL, "sources_v1.jsonl"), encoding="utf-8") as f:
        sources = {s["src"]: s for s in map(json.loads, f)}
    rows = []
    for path in sorted(glob.glob(os.path.join(EVAL, "draft", "q_*.tsv"))):
        rows += read_tsv(path)
    out, warn = [], []
    for src, question in rows:
        s = sources[int(src)]
        if name_core(s["item_name"]) not in question.replace(" ", ""):
            warn.append(f"  #{src} '{question}' ↔ {s['item_name']}")
        out.append({"qid": f"q{int(src):03d}", "question": question.strip(), "gold_chunk_id": s["chunk_id"],
                    "gold_item_seq": s["item_seq"], "gold_item_name": s["item_name"], "section": s["section"],
                    "gold_text_hash": s["text_hash"], "status": "draft"})
    assert len(out) == len(sources) == len({o["qid"] for o in out}), "질문 수와 정답 조각 수가 다릅니다"
    # 검수 반영 (초안은 그대로 두고 review_v1.tsv의 수정·제외를 여기서 적용)
    review = {}
    rpath = os.path.join(EVAL, "review_v1.tsv")
    if os.path.exists(rpath):
        for qid, action, new_q, reason, by in read_tsv(rpath)[1:]:
            review[qid] = (action, new_q, reason, by)
    for o in out:
        if o["qid"] in review:
            action, new_q, reason, by = review[o["qid"]]
            o["status"] = {"fix": "fixed", "drop": "dropped", "ok": "checked"}[action]
            o["review"] = {"by": by, "reason": reason, "original": o["question"]}
            if action == "fix":
                o["question"] = new_q
    # dev(방법 고르기) / test(최종 보고) 반반, 항목별 비율 유지. seed 고정.
    rng = random.Random(7)
    for section in sorted({o["section"] for o in out}):
        group = [o for o in out if o["section"] == section]
        rng.shuffle(group)
        for i, o in enumerate(group):
            o["split"] = "dev" if i % 2 == 0 else "test"
    with open(os.path.join(EVAL, "questions_v1.jsonl"), "w", encoding="utf-8") as f:
        for o in out:
            if o["status"] == "dropped":
                continue
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    refuse = [{"qid": q, "question": text, "category": cat}
              for q, cat, text in read_tsv(os.path.join(EVAL, "draft", "refuse_v1.tsv"))]
    with open(os.path.join(EVAL, "refuse_v1.jsonl"), "w", encoding="utf-8") as f:
        for o in refuse:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    n_dev = sum(o["split"] == "dev" for o in out)
    print(f"답이 있는 질문 {len(out)}개 (dev {n_dev} / test {len(out) - n_dev}), 답하면 안 되는 질문 {len(refuse)}개")
    if warn:
        print(f"제품명 앞 3글자가 질문에 없는 경우 {len(warn)}개 (줄여 부른 이름인지 확인):")
        print("\n".join(warn))


if __name__ == "__main__":
    main()
