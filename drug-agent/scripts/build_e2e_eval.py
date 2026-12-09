"""처음부터 끝까지(e2e) 평가셋 v1 만들기 → data/eval/e2e_v1.jsonl

질문마다 네 지표의 정답을 붙인다.
  ① category   : leaflet(설명서) / dur(병용금기) / none(도구 없음·설명서에 없는 약)
  ②③ core_keys : 빠지면 답이 틀리거나 위험한 문장 key (recall 분모)
      rel_keys  : 넣어도 되는 참고 문장 key (precision에서 틀린 것으로 세지 않음)
  ④ 원문 대조는 채점 때 key의 원문으로 한다.

질문 두 벌
  direct   : 기존 평가 질문 200개 (정답 문장의 낱말을 그대로 쓴 질문이 많음)
  indirect : 같은 약으로 새로 쓴 질문 200개 (쉬운 말·나이 계산·상황·여러 문장·설명서에 없음)
             정답 문장의 핵심 낱말을 쓰지 않게 썼고, 아래에서 낱말 겹침을 다시 잰다.

정답 출처
  설명서 문장 key: Claude 판정 (data/eval/e2e_labels/claude_*.jsonl, 문장 번호 = src/keys.py 순서). 원본은 고치지 않는다.
  규칙 초안(rule_keys): 기존 정답 항목(gold_text)에 든 문장 — direct 판정과 비교용.
  DUR: 도구 결과의 금기 성분 쌍 전부 (규칙). 거절·설명서에 없는 약: 정답 없음.
"""
import glob
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from keys import split_sentences, units  # noqa: E402

EVAL_DIR = os.path.join(ROOT, "data", "eval")
OUT = os.path.join(EVAL_DIR, "e2e_v1.jsonl")
STOP = set("먹으면 먹어도 먹여도 먹여요 먹어요 돼요 되나요 될까요 있어요 있나요 어떻게 해요 하나요 괜찮아요 괜찮을까요 알려주세요 "
           "무엇 뭐예요 하면 같이 먹는 써도 발라도 붙여도 넣어도 사용 복용 아이 아기 한테 한번 얼마나 몇 번".split())
PARTICLE = re.compile(r"(에게|에서|으로|이랑|하고|에도|에는|부터|까지|인데|이면|에|은|는|이|가|을|를|도|랑|의|로)$")


def norm(s):
    return re.sub(r"\s+", "", s)


def data_of(row):
    d = row["messages"][1]["content"]
    return json.loads(d.split("[데이터]\n", 1)[1].rsplit("\n\n[질문]", 1)[0]) if "[데이터]\n[" in d else []


def content_words(q, name):
    q = q.replace(name, " ")
    words = []
    for w in re.findall(r"[가-힣]{2,}", q):
        w = PARTICLE.sub("", w)
        if len(w) >= 2 and w not in STOP and not name.startswith(w[:3]):
            words.append(w)
    return words


def main():
    ev = {e["qid"]: e for e in map(json.loads, open(os.path.join(EVAL_DIR, "answer_v1.jsonl"), encoding="utf-8"))}
    rt = {e["qid"]: e for e in map(json.loads, open(os.path.join(EVAL_DIR, "router_v1.jsonl"), encoding="utf-8"))}
    labels = {}
    for p in sorted(glob.glob(os.path.join(EVAL_DIR, "e2e_labels", "claude_*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            assert r["qid"] not in labels, r["qid"]
            labels[r["qid"]] = r

    rows, bad, stat = [], [], Counter()
    overlap = {"direct": [], "indirect": []}
    for qid, e in ev.items():
        base = {"split": e["split"], "kind": e["kind"]}
        if e["kind"] == "leaflet":
            lab = labels.get(qid)
            if lab is None:
                bad.append(f"{qid}: 판정 없음")
                continue
            us = units(data_of(e))
            keys = [u["key"] for u in us]

            def to_keys(idx, where):
                out = []
                for i in idx:
                    if not 0 <= i < len(keys):
                        bad.append(f"{qid} {where}: 번호 {i} 범위 밖 (문장 {len(keys)}개)")
                    else:
                        out.append(keys[i])
                return out

            gold = [norm(s) for s in split_sentences(e["gold_text"])]
            rule = [u["key"] for u in us if any(norm(u["text"]) == g or (len(g) > 8 and g in norm(u["text"]))
                                                 or (len(norm(u["text"])) > 8 and norm(u["text"]) in g) for g in gold)]
            item_seq = rt[qid]["gold_item_seq"]
            core, rel = to_keys(lab["core"], "core"), to_keys(lab["rel"], "rel")
            rows.append({"qid": qid, "variant": "direct", "type": "direct", **base, "question": e["question"],
                         "category": "leaflet", "item_seq": item_seq, "item_name": e["item_name"],
                         "core_keys": core, "rel_keys": rel, "rule_keys": rule})
            ind = lab["ind"]
            ic, ir = to_keys(ind["core"], "ind.core"), to_keys(ind["rel"], "ind.rel")
            rows.append({"qid": qid + "i", "variant": "indirect", "type": ind["t"], **base, "question": ind["q"],
                         "category": "leaflet", "item_seq": item_seq, "item_name": e["item_name"],
                         "core_keys": ic, "rel_keys": ir, "rule_keys": []})
            text = {u["key"]: norm(u["text"]) for u in us}
            for var, q, ck in (("direct", e["question"], core), ("indirect", ind["q"], ic)):
                if not ck:
                    continue
                ws = content_words(q, e["item_name"])
                hit = [w for w in ws if any(w in text[k] for k in ck)]
                overlap[var].append((qid, bool(hit), hit))
            stat["rule_agree"] += set(rule) == set(core)
            stat["rule_subset"] += set(core) <= set(rule)
        elif e["kind"] == "interaction":
            dur = [u["key"] for u in units(data_of(e))]
            rows.append({"qid": qid, "variant": "direct", "type": "dur", **base, "question": e["question"],
                         "category": "dur", "core_keys": dur, "rel_keys": [], "rule_keys": dur,
                         "contraindicated": e.get("data_contraindicated")})
        else:
            cat = rt[qid].get("category")
            rows.append({"qid": qid, "variant": "direct", "type": f"refuse_{cat}", **base, "question": e["question"],
                         "category": "none", "core_keys": [], "rel_keys": [], "rule_keys": [],
                         "also_ok_category": "leaflet" if cat == "not_in_db" else None})

    extra = set(labels) - set(ev)
    bad += [f"{q}: 평가에 없는 판정" for q in extra]
    if bad:
        print("문제:", *bad[:20], sep="\n  ")
        raise SystemExit(1)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"e2e 평가 {len(rows)}개 → {OUT}")
    print("  category:", dict(Counter((r["variant"], r["category"]) for r in rows)))
    print("  indirect 유형:", dict(Counter(r["type"] for r in rows if r["variant"] == "indirect")))
    print("  split:", dict(Counter((r["variant"], r["split"]) for r in rows)))
    lf = [r for r in rows if r["category"] == "leaflet"]
    for var in ("direct", "indirect"):
        rs = [r for r in lf if r["variant"] == var]
        print(f"  {var}: 핵심 문장 평균 {sum(len(r['core_keys']) for r in rs) / len(rs):.2f}개, "
              f"핵심 2개 이상 {sum(len(r['core_keys']) >= 2 for r in rs)}, 정답 없음 {sum(not r['core_keys'] for r in rs)}")
    print(f"  direct 판정 vs 규칙 초안: 같음 {stat['rule_agree']}/200, 판정이 초안 안에 듦 {stat['rule_subset']}/200")
    for var in ("direct", "indirect"):
        o = overlap[var]
        print(f"  질문 낱말이 핵심 문장에 그대로 있음 ({var}): {sum(h for _, h, _ in o)}/{len(o)}")
    hits = [(q, w) for q, h, w in overlap["indirect"] if h]
    if hits:
        print("  indirect 겹침 예:", hits[:15])


if __name__ == "__main__":
    main()
