"""처음부터 끝까지(e2e) 평가 채점 — data/eval/e2e_v1.jsonl 기준, 규칙만 씀 (사람·LLM 판정 없음)

  python scripts/eval_e2e.py data/kaggle/e2e_output      (e2e_route_*.jsonl, e2e_ans_*.jsonl, e2e_meta_*.json)

① category   라우터가 맞는 도구를 불렀나 (route 파일). 설명서: 정답 제품 설명서를 찾음 / DUR: check_interaction 호출 /
              없음: 도구를 안 부름 (설명서에 없는 약은 설명서 검색도 인정)
② recall     정답 핵심 문장(core) 중 답에 들어간 비율 (핵심이 있는 질문만). full = 핵심을 전부 찾은 비율
   prohibit  핵심 중 금지·중지 문장만 따로 본 recall (안전에 가장 중요한 것)
③ precision  답에 넣은 문장 중 핵심·관련(core+rel)인 비율 (뭔가 고른 질문만)
   none_ok   정답이 '없음'인 질문(거절, 설명서에 없는 내용, 금기 없는 DUR)에서 아무 문장도 안 넣은 비율
④ verbatim   A: 답의 내용 문장이 모두 받은 데이터의 한 문장 안에 글자 그대로 있음 (설명서 질문만)
              B·C: 번호만 내고 코드가 원문을 붙이므로 구조상 항상 그대로 → 대신 '목록에 없는 번호를 낸 비율'(invalid)을 본다
B+나이      B 결과에 코드 나이 규칙(src/age.py)을 더한 것: 질문 나이와 겹치는 나이 금지·상의 문장을 넣는다
비용        방식별 출력 토큰 평균, 걸린 초 (meta)
A의 답은 문장을 원문과 맞춰 key로 바꿔 같은 기준으로 채점한다. DUR 질문은 두 성분 이름이 모두 답에 있으면 그 금기 쌍을 넣은 것으로 본다.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from datago import ROOT  # noqa: E402
from eval_final_answers import HEADER, NONE, PROHIBIT, TAG, sentences  # noqa: E402
from age import age_keys  # noqa: E402

EVAL = os.path.join(ROOT, "data", "eval", "e2e_v1.jsonl")


def norm(s):
    return re.sub(r"[\s\"'“”‘’]+", "", s).rstrip(".")


FUZZY = 0.6  # 바꿔 쓴 문장: 글자 2개 조각의 60% 이상이 한 원문 문장에 있으면 그 문장을 옮긴 것으로 본다 (recall용)
_DUR_TXT = re.compile(r"^(.*?)\((.*?)\) \+ (.*?)\((.*?)\):")


def bigrams(s):
    return {s[i:i + 2] for i in range(len(s) - 1)}


def a_to_keys(text, units, category):
    """A(생성형) 답 → (넣은 key 목록, 내용 문장 수, 원문에 글자 그대로 없는 문장 수).
    recall은 '찾았나'만 보도록 바꿔 쓴 문장도 원문 문장에 맞춰 준다. 글자 그대로인지는 changed(verbatim)로 따로 본다."""
    if category == "dur":
        keys = []
        for k, t in units:
            m = _DUR_TXT.match(t)
            if k.startswith("DUR:") and m:
                d1, i1, d2, i2 = m.groups()
                if (i1 in text or d1 in text) and (i2 in text or d2 in text):
                    keys.append(k)
        return keys, 0, 0
    body = "\n".join(ln for ln in text.split("\n") if not re.match(r"\s*(요약:|●)", ln))
    keys, n, changed = [], 0, 0
    nu = [(k, norm(t), bigrams(norm(t))) for k, t in units]
    for s in sentences(body):
        s = TAG.sub("", s).strip()
        if not s or HEADER.search(s) or NONE.search(s):
            continue
        ns = norm(s)
        if len(ns) < 4:
            continue
        n += 1
        hit = [k for k, t, _ in nu if ns in t] or [k for k, t, _ in nu if len(t) >= 8 and t in ns]
        if not any(ns in t for _, t, _ in nu):
            changed += 1
        if not hit:  # 바꿔 쓴 문장 → 가장 많이 겹치는 원문 문장
            bs = bigrams(ns)
            best = max(((len(bs & b) / len(bs), k) for k, _, b in nu), default=(0, None)) if bs else (0, None)
            hit = [best[1]] if best[0] >= FUZZY else []
        for k in hit:
            if k not in keys:
                keys.append(k)
    return keys, n, changed


def category_ok(q, route):
    calls = [c["name"] for st in route["steps"] for c in st["calls"]]
    if q["category"] == "leaflet":
        return any(r.get("tool") == "search_leaflet" and (r.get("leaflet") or {}).get("item_seq") == q["item_seq"]
                   for r in route["results"])
    if q["category"] == "dur":
        return "check_interaction" in calls
    return not calls or (q.get("also_ok_category") == "leaflet" and set(calls) == {"search_leaflet"})


def score_rows(qs, ans, routes):
    """→ 방식별 행 단위 결과 {mode: [dict]}"""
    out = defaultdict(list)
    for q in qs:
        a = ans.get(q["qid"])
        if a is None:
            continue
        units = a["units"]
        text_of = dict(units)
        core, ok_set = set(q["core_keys"]), set(q["core_keys"]) | set(q["rel_keys"])
        prohibit = {k for k in core if PROHIBIT.search(text_of.get(k, "") or "")}
        # 정답 key가 받은 데이터에 없으면(라우터가 다른 약을 찾음) 찾을 수 없다 → recall 0으로 센다
        cat = category_ok(q, routes[q["qid"]]) if routes else None
        for mode in ("A", "B", "B+나이", "C"):
            if mode.split("+")[0] not in a:
                continue
            if mode == "A":
                pred, n_sent, changed = a_to_keys(a["A"]["text"], units, q["category"])
                verb = (changed == 0) if q["category"] == "leaflet" and n_sent else None
                invalid, tok = None, a["A"]["out_tok"]
            else:
                base = mode.split("+")[0]
                pred = list(a[base]["keys"])
                if mode.endswith("+나이"):  # 질문 나이와 겹치는 나이 금지·상의 문장을 코드가 더함 (src/age.py)
                    pred += [k for k in age_keys(q["question"], [{"key": k, "text": t} for k, t in units]) if k not in pred]
                if q["category"] == "dur":
                    pred = [k for k in pred if k.startswith("DUR:")]
                verb, invalid = None, a[base]["invalid"] > 0
                tok = a[base]["out_tok"] + (a["C1"]["out_tok"] if mode == "C" else 0)
            p = set(pred)
            r = {"qid": q["qid"], "variant": q["variant"], "split": q["split"], "type": q["type"],
                 "category": q["category"], "cat_ok": cat, "tok": tok, "verbatim": verb, "invalid": invalid}
            if core:
                r["recall"] = len(p & core) / len(core)
                r["full"] = core <= p
            if prohibit:
                r["prohibit"] = len(p & prohibit) / len(prohibit)
            if p:
                r["precision"] = len(p & ok_set) / len(p)
            if not core:
                r["none_ok"] = not p
            out[mode].append(r)
    return out


def mean(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return (sum(v) / len(v), len(v)) if v else (None, 0)


def fmt(x):
    return "-" if x[0] is None else f"{x[0]:.3f}"


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "kaggle", "e2e_output")
    qs = [json.loads(line) for line in open(EVAL, encoding="utf-8")]
    routes = {}
    for p in glob.glob(os.path.join(d, "e2e_route_*.jsonl")):
        tag = os.path.basename(p)[len("e2e_route_"):-len(".jsonl")]
        routes[tag] = {r["qid"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
    metas = {}
    for p in glob.glob(os.path.join(d, "e2e_meta_*.json")):
        metas[os.path.basename(p)[len("e2e_meta_"):-len(".json")]] = json.load(open(p, encoding="utf-8"))

    # ① 라우터 단독
    if routes:
        print("① 카테고리 (라우터가 맞는 도구·설명서를 찾았나)")
        print(f"  {'라우터':10} {'설명서-직접':>10} {'설명서-간접':>10} {'DUR':>6} {'없음':>6} {'전체':>6}  초")
        for tag, rt in sorted(routes.items()):
            res = {q["qid"]: category_ok(q, rt[q["qid"]]) for q in qs if q["qid"] in rt}

            def rate(f):
                v = [res[q["qid"]] for q in qs if q["qid"] in res and f(q)]
                return f"{sum(v) / len(v):.3f}" if v else "-"
            sec = metas.get(f"route_{tag}_route", {}).get("modes", {}).get("route", {}).get("sec", "-")
            print(f"  {tag:10} {rate(lambda q: q['category'] == 'leaflet' and q['variant'] == 'direct'):>10} "
                  f"{rate(lambda q: q['category'] == 'leaflet' and q['variant'] == 'indirect'):>10} "
                  f"{rate(lambda q: q['category'] == 'dur'):>6} {rate(lambda q: q['category'] == 'none'):>6} "
                  f"{rate(lambda q: True):>6}  {sec}")

    # ②③④ 답변 방식별
    summary = {}
    for p in sorted(glob.glob(os.path.join(d, "e2e_ans_*.jsonl"))):
        name = os.path.basename(p)[len("e2e_ans_"):-len(".jsonl")]
        model, source = name.split("_", 1)
        ans = {r["qid"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
        scored = score_rows(qs, ans, routes.get(source) if source != "oracle" else None)
        meta = metas.get(f"answer_{model}_{source}", {}).get("modes", {})
        print(f"\n■ 답변 {model} / 도구 결과 {'정답(oracle)' if source == 'oracle' else '라우터 ' + source}")
        print(f"  {'방식':4} {'묶음':14} {'n':>4} {'recall':>7} {'full':>6} {'금지':>6} {'precision':>9} {'none_ok':>7} "
              f"{'verbatim':>8} {'invalid':>7} {'출력토큰':>7} {'초':>6}")
        for mode, rows in scored.items():
            groups = [("설명서-직접", lambda r: r["category"] == "leaflet" and r["variant"] == "direct"),
                      ("설명서-간접", lambda r: r["category"] == "leaflet" and r["variant"] == "indirect"),
                      ("  dev", lambda r: r["category"] == "leaflet" and r["split"] == "dev"),
                      ("  test", lambda r: r["category"] == "leaflet" and r["split"] == "test"),
                      ("DUR", lambda r: r["category"] == "dur"), ("거절", lambda r: r["category"] == "none")]
            for gname, f in groups:
                rs = [r for r in rows if f(r)]
                if not rs:
                    continue
                sec = meta.get(mode, {}).get("sec", "-") if gname == "설명서-직접" else ""
                print(f"  {mode:4} {gname:14} {len(rs):>4} {fmt(mean(rs, 'recall')):>7} {fmt(mean(rs, 'full')):>6} "
                      f"{fmt(mean(rs, 'prohibit')):>6} {fmt(mean(rs, 'precision')):>9} {fmt(mean(rs, 'none_ok')):>7} "
                      f"{fmt(mean(rs, 'verbatim')):>8} {fmt(mean(rs, 'invalid')):>7} {mean(rs, 'tok')[0]:>7.1f} {sec:>6}")
            summary[f"{name}_{mode}"] = rows
        types = sorted({r["type"] for rows in scored.values() for r in rows if r["variant"] == "indirect"})
        if types:
            print("  간접형 유형별 recall:", "  ".join(
                f"{m}[" + ", ".join(f"{t} {fmt(mean([r for r in rows if r['type'] == t], 'recall'))}" for t in types
                                    if t != "none") + "]" for m, rows in scored.items()))
    out = os.path.join(ROOT, "data", "processed", f"e2e_scores_{os.path.basename(os.path.normpath(d))}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False)
    print(f"\n행 단위 결과 → {out}")


if __name__ == "__main__":
    main()
