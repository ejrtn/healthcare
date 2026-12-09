"""검색 평가: 평가 질문마다 상위 k개를 찾아 정답이 들어 있는지 채점한다.

  python scripts/eval_retrieval.py bm25

지표 (모두 상위 k개 기준)
  strict@k   정답 조각(그 제품의 그 항목)을 찾은 비율
  lenient@k  같은 항목·같은 문구의 조각(복제약 포함)을 찾은 비율
  item@k     정답 제품의 조각을 하나라도 찾은 비율 (제품은 맞혔는지)
  MRR@10     정답 조각의 순위 역수 평균 (엄격 기준)
결과: results/retrieval_<이름>.json (질문별 순위 포함 — 오류 분석에 사용)
"""
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from corpus import load_chunks  # noqa: E402
from datago import ROOT  # noqa: E402
import intent  # noqa: E402
import retrievers  # noqa: E402

KS = (1, 5, 10)
RETRIEVERS = {
    "bm25": retrievers.BM25,
    "bm25_char2": lambda ch: retrievers.BM25(ch, analyzer="char2"),
    "bm25_char3": lambda ch: retrievers.BM25(ch, analyzer="char3"),
    "rrf_kiwi_char2": lambda ch: retrievers.RRF([retrievers.BM25(ch), retrievers.BM25(ch, analyzer="char2")]),
    "twostage": lambda ch: retrievers.TwoStage(ch),
    **{f"twostage_rule_w{w}": (lambda w: lambda ch: retrievers.TwoStage(ch, section_prior=intent.section_prior,
                                                                       prior_weight=w))(w) for w in (2, 5, 10, 20)},
}


def load_questions(path=os.path.join(ROOT, "data", "eval", "questions_v1.jsonl")):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def first_rank(ids, ok):
    for r, i in enumerate(ids, 1):
        if ok(i):
            return r
    return None


def evaluate(retriever, chunks, questions, depth=10):
    rows = []
    for q in questions:
        hits = retriever.search(q["question"], depth)
        ids = [i for i, _ in hits]
        strict = first_rank(ids, lambda i: chunks[i]["chunk_id"] == q["gold_chunk_id"])
        lenient = first_rank(ids, lambda i: chunks[i]["section"] == q["section"]
                             and chunks[i]["text_hash"] == q["gold_text_hash"])
        item = first_rank(ids, lambda i: chunks[i]["item_seq"] == q["gold_item_seq"])
        rows.append({"qid": q["qid"], "section": q["section"], "rank_strict": strict, "rank_lenient": lenient,
                     "rank_item": item, "top": [chunks[i]["chunk_id"] for i in ids[:5]]})
    return rows


def summarize(rows):
    def rate(key, k):
        return sum(1 for r in rows if r[key] and r[key] <= k) / len(rows)
    s = {f"strict@{k}": rate("rank_strict", k) for k in KS}
    s.update({f"lenient@{k}": rate("rank_lenient", k) for k in (1, 5)})
    s["item@1"] = rate("rank_item", 1)
    s["item@5"] = rate("rank_item", 5)
    s["MRR@10"] = sum(1 / r["rank_strict"] for r in rows if r["rank_strict"]) / len(rows)
    return {k: round(v, 3) for k, v in s.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="bm25", choices=sorted(RETRIEVERS))
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"],
                    help="dev: 방법 고르기용 (기본) / test: 최종 보고에만 / all")
    args = ap.parse_args()
    name = args.name
    chunks = load_chunks()
    questions = [q for q in load_questions() if args.split == "all" or q["split"] == args.split]
    t = time.time()
    retriever = RETRIEVERS[name](chunks)
    build = time.time() - t
    t = time.time()
    rows = evaluate(retriever, chunks, questions)
    per_q = (time.time() - t) / len(questions) * 1000
    total = summarize(rows)
    by_section = defaultdict(list)
    for r in rows:
        by_section[r["section"]].append(r)
    sections = {sec: {"n": len(rs), **summarize(rs)} for sec, rs in by_section.items()}
    out = {"retriever": name, "split": args.split, "n_questions": len(questions), "n_chunks": len(chunks), "summary": total,
           "by_section": sections, "build_sec": round(build, 1), "ms_per_query": round(per_q, 1), "rows": rows}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    path = os.path.join(ROOT, "results", f"retrieval_{name}_{args.split}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[{name} / {args.split}] 질문 {len(questions)}개, 조각 {len(chunks)}개, 색인 {build:.1f}s, 질문당 {per_q:.1f}ms")
    print("  " + "  ".join(f"{k} {v:.3f}" for k, v in total.items()))
    print("  항목별 strict@5 / item@5:")
    for sec, s in sections.items():
        print(f"    {sec:5s} n={s['n']:3d}  strict@5 {s['strict@5']:.3f}  lenient@5 {s['lenient@5']:.3f}  item@5 {s['item@5']:.3f}")
    print(f"  → {path}")


if __name__ == "__main__":
    main()
