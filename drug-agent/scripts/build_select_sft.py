"""번호 고르기(B 방식) 학습 데이터 D / G / D+G → data/train/select_{D,G,DG}/{train,valid}.jsonl

입력은 실제 서비스(B)와 같다: keys.keyed_messages(질문, 문장 목록, SELECT_PROMPT). 정답은 "S3, S7" 또는 "없음".
  D   약 데이터. answer_sft_v3의 질문·도구 결과를 그대로 쓰고, 정답 답변에 들어간 원문 문장의 번호를 정답으로 한다
      (v3 답변은 규칙으로 고른 원문 문장을 그대로 옮긴 것이므로 번호로 바로 바뀐다. 못 맞추는 행은 버림).
      평가 제품·쌍·질문과 '술' 질문은 v3를 만들 때 이미 뺐다.
  G   약이 아닌 규칙 문서 (scripts/gen_general_docs.py). 놀이기구·영화·수영장·헌혈·체험 제한, 음식 알레르기,
      기내 반입, 동물원 목록, 함께 쓰면 안 되는 생활용품 조합. 정답은 코드가 정한다.
  DG  D 절반 + G 절반 (전체 크기는 D, G와 같게 → 데이터 양이 아니라 종류의 차이만 비교)
  L   생활 표현 → 설명서 용어 잇기 (scripts/lay_terms.py). 평가에 없는 제품의 설명서에, 질문은 일상 표현
      ("판막 수술 후로 피 검사하면서 먹는 약이 있는데"), 정답은 그 개념이 든 금지·상의 문장(또는 효능 문장).
      개념의 25%는 seed로 골라 학습에서 빼고(holdout) 평가에서 '처음 보는 개념'으로 본다 → select_DGL/concepts.json
      설명서에 그 개념이 없으면 정답은 '없음' (15%)
  DGL D 500 + G 500 + L 500 (크기는 같게)
문장이 하나도 없는 행(약을 못 찾음, 금기 없는 DUR, 데이터 없음)은 서비스에서 모델을 부르지 않으므로 학습에도 넣지 않는다.

  python scripts/build_select_sft.py
"""
import json
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from datago import ROOT  # noqa: E402
from gen_general_docs import generate  # noqa: E402
from keys import SELECT_PROMPT, keyed_messages, leaflet_units, units  # noqa: E402
from lay_terms import CONCEPTS, HOLDOUT_FRAC  # noqa: E402

SRC = os.path.join(ROOT, "data", "train", "answer_sft_v3")
N = 1500          # 종류마다 학습 행 수 (DG는 D 750 + G 750)
N_VALID = 80
SEED = 41
_LINE = re.compile(r"^\[(.+?)\] (.+)$")
_PAIR = re.compile(r"^- (.+?) \+ (.+?): ")


def target(idx):
    return ", ".join(f"S{i}" for i in sorted(idx)) if idx else "없음"


def row(rid, source, kind, question, us, gold, meta=None):
    """→ 학습 행. 정답 문장이 길이 제한으로 잘려 안 보이면 None"""
    msgs, shown, _ = keyed_messages(question, us, SELECT_PROMPT)
    if any(i not in shown for i in gold):
        return None
    return {"id": rid, "source": source, "kind": kind,
            "messages": msgs + [{"role": "assistant", "content": target(gold)}],
            "meta": {"gold_keys": [us[i]["key"] for i in sorted(gold)], "n_units": len(us), **(meta or {})}}


def d_rows(split):
    """answer_sft_v3 → D 행. (행 목록, 버린 이유 Counter)"""
    out, skip = [], Counter()
    for line in open(os.path.join(SRC, f"{split}.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        user, ans = r["messages"][1]["content"], r["messages"][2]["content"]
        if "[데이터]\n[" not in user:
            skip["no_data"] += 1
            continue
        data = json.loads(user.split("[데이터]\n", 1)[1].rsplit("\n\n[질문]", 1)[0])
        q = user.rsplit("[질문]\n", 1)[1]
        us = units(data)
        if not us:
            skip[f"no_units:{r['kind']}"] += 1
            continue
        gold = set()
        if r["kind"] == "section":
            gold = {i for i, u in enumerate(us) if u["section"] == r["meta"]["section"]}
        elif r["kind"] in ("topic", "term"):
            bad = False
            for ln in ans.split("\n"):
                m = _LINE.match(ln)
                if not m:
                    continue
                hit = [i for i, u in enumerate(us) if u["section"] == m.group(1) and u["text"] == m.group(2).strip()]
                if not hit:
                    bad = True
                gold |= set(hit)
            if bad or not gold:
                skip[f"unmatched:{r['kind']}"] += 1
                continue
        elif r["kind"] == "pair_pos":
            for ln in ans.split("\n"):
                m = _PAIR.match(ln)
                if m:
                    k = "DUR:" + "|".join(sorted((m.group(1), m.group(2))))
                    gold |= {i for i, u in enumerate(us) if u["key"] == k}
            if not gold:
                skip["unmatched:pair_pos"] += 1
                continue
        elif r["kind"] != "topic_absent":  # topic_absent: 설명서에 그 내용이 없음 → '없음'
            skip[f"kind:{r['kind']}"] += 1
            continue
        x = row(r["id"], "D", r["kind"], q, us, gold, {"split_src": split})
        if x is None:
            skip["cut"] += 1
            continue
        out.append(x)
    return out, skip


def g_rows(n, seed, prefix):
    out = []
    for k, ex in enumerate(generate(n * 2, seed)):
        us = [{kk: v for kk, v in u.items() if kk != "tags"} for u in ex["units"]]
        x = row(f"{prefix}_{k:05d}", "G", ex["qtype"], ex["question"], us, set(ex["gold"]), {"domain": ex["domain"]})
        if x:
            out.append(x)
        if len(out) >= n:
            break
    return out


RESTRICT = re.compile(r"마십시오|마세요|상의|지시|금기|투여하지|복용하지|사용하지|중지|주의하")
FORMS = [("eye", r"점안|눈에 넣", ["넣어도 돼요?", "넣어도 괜찮을까요?"]),
         ("patch", r"붙이|붙입|첩부|부착", ["붙여도 돼요?", "붙여도 괜찮아요?"]),
         ("spray", r"뿌리|뿌립|분무", ["뿌려도 돼요?", "뿌려도 괜찮을까요?"]),
         ("topical", r"바르|바릅|도포|문지", ["발라도 돼요?", "발라도 괜찮아요?", "써도 되나요?"]),
         ("oral", r"", ["먹어도 돼요?", "먹어도 괜찮을까요?", "같이 먹어도 되나요?", "복용해도 될까요?"])]
EFFECT_V = {"oral": ["먹으면 나아요?", "먹으면 효과 있어요?"], "topical": ["바르면 나아요?", "발라도 효과 있어요?"]}


def l_products():
    """평가에 없는 제품의 설명서 → [(이름, 문장 목록, 사용 형태)]"""
    sys.path.insert(0, os.path.dirname(__file__))
    from build_router_eval import INJECTION, short_name
    from corpus import load_chunks
    from rag import Rag
    rag = Rag(load_chunks())
    ev_items = set()
    for fn in ("router_v1.jsonl", "e2e_v1.jsonl"):
        for line in open(os.path.join(ROOT, "data", "eval", fn), encoding="utf-8"):
            q = json.loads(line)
            ev_items |= {q.get("gold_item_seq"), q.get("item_seq")}
    out = []
    for seq in sorted(rag.ret.by_item):
        lf = rag.context(seq)
        nm = lf["item_name"]
        if seq in ev_items or INJECTION.search(nm) or chr(10) in nm.strip():
            continue
        use = lf["sections"].get("사용법", "")
        form = next(f for f, pat, _ in FORMS if not pat or re.search(pat, use))
        out.append((short_name(nm), leaflet_units(lf), form))
    return out


def concept_gold(c, us):
    pat = re.compile(c["leaf"])
    if c["kind"] == "effect":
        return {i for i, u in enumerate(us) if u["section"] == "효능" and pat.search(u["text"])}
    return {i for i, u in enumerate(us) if u["section"] in ("주의사항", "경고", "상호작용")
            and RESTRICT.search(u["text"]) and pat.search(u["text"])}


def l_rows(n, seed, names, prods, prefix):
    """개념 names로 L 행 n개"""
    rng = random.Random(seed)
    pos = {k: [(nm, us, f) for nm, us, f in prods if concept_gold(CONCEPTS[k], us)] for k in names}
    names = [k for k in names if len(pos[k]) >= 3]
    out, seen = [], set()
    while len(out) < n:
        k = rng.choice(names)
        c = CONCEPTS[k]
        neg = rng.random() < 0.15
        if neg:  # 그 개념이 설명서 어디에도 없는 제품 → '없음'
            pat = re.compile(c["leaf"])
            nm, us, form = rng.choice(prods)
            if any(pat.search(u["text"]) for u in us):
                continue
            gold = set()
        else:
            nm, us, form = rng.choice(pos[k])
            gold = concept_gold(c, us)
        if c["kind"] == "effect":
            verbs = EFFECT_V.get(form if form in EFFECT_V else ("oral" if form == "oral" else "topical"))
        else:
            verbs = [v for f, _, vs in FORMS if f == form for v in vs]
            if k not in ("acetaminophen", "nsaid", "cold_med", "sedative", "antidepressant", "anticoagulant", "epilepsy",
                         "parkinson", "diuretic", "steroid", "contraceptive", "antacid", "antibiotic", "iron_calcium",
                         "methotrexate", "lithium"):
                verbs = [v for v in verbs if not v.startswith("같이")]
        lay, v = rng.choice(c["lay"]), rng.choice(verbs)
        body = lay.replace("{v}", v) if "{v}" in lay else f"{lay} {v}"
        q = f"{nm} {body}" if rng.random() < 0.7 else f"{body.replace(v, '').strip()} {nm} {v}"
        if (q, nm) in seen:
            continue
        seen.add((q, nm))
        x = row(f"{prefix}_{len(out):05d}", "L", k, q, us, gold, {"concept": k, "neg": neg})
        if x:
            out.append(x)
    return out


def write(name, train, valid):
    d = os.path.join(ROOT, "data", "train", f"select_{name}")
    os.makedirs(d, exist_ok=True)
    for split, rows in (("train", train), ("valid", valid)):
        with open(os.path.join(d, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    nones = sum(r["messages"][-1]["content"] == "없음" for r in train)
    n_sel = [len(r["meta"]["gold_keys"]) for r in train]
    print(f"select_{name}: 학습 {len(train)} / 검증 {len(valid)}  종류 {dict(Counter(r['kind'] for r in train))}")
    print(f"   '없음' {nones}, 정답 문장 수 평균 {sum(n_sel) / len(n_sel):.2f}, 문장 목록 평균 "
          f"{sum(r['meta']['n_units'] for r in train) / len(train):.1f}")


def main():
    rng = random.Random(SEED)
    d_train, s1 = d_rows("train")
    d_valid, s2 = d_rows("valid")
    print("D 변환:", len(d_train), "/", len(d_valid), " 버림:", dict(s1 + s2))
    g_train = g_rows(N, SEED, "g")
    g_valid = g_rows(N_VALID, SEED + 100, "gv")  # 다른 seed → 다른 문서·질문
    gq = {r["messages"][1]["content"] for r in g_train}
    g_valid = [r for r in g_valid if r["messages"][1]["content"] not in gq]
    print("G 생성:", len(g_train), "/", len(g_valid), " 분야:", dict(Counter(r["meta"]["domain"] for r in g_train)))

    rng.shuffle(d_train)
    rng.shuffle(d_valid)
    d_use = d_train[:N]
    write("D", d_use, d_valid[:N_VALID])
    write("G", g_train, g_valid)
    half = N // 2
    dg = d_use[:half] + g_train[:half]
    rng.shuffle(dg)
    write("DG", dg, d_valid[:N_VALID // 2] + g_valid[:N_VALID // 2])

    # L: 생활 표현 잇기. 개념 일부는 학습에서 뺀다
    names = sorted(CONCEPTS)
    hold = sorted(random.Random(SEED).sample(names, round(len(names) * HOLDOUT_FRAC)))
    seen_c = [k for k in names if k not in hold]
    prods = l_products()
    third = N // 3
    l_train = l_rows(third, SEED, seen_c, prods, "l")
    l_valid = l_rows(N_VALID // 3, SEED + 100, seen_c, prods, "lv")
    lq = {r["messages"][1]["content"] for r in l_train}
    l_valid = [r for r in l_valid if r["messages"][1]["content"] not in lq]
    print("L 생성:", len(l_train), "/", len(l_valid), " 제품", len(prods), " 학습 개념", len(seen_c), " 뺀 개념", hold)
    print("   개념별:", dict(Counter(r["kind"] for r in l_train)))
    dgl = d_use[:third] + g_train[:third] + l_train
    rng.shuffle(dgl)
    write("DGL", dgl, d_valid[:N_VALID // 3] + g_valid[:N_VALID // 3] + l_valid)
    with open(os.path.join(ROOT, "data", "train", "select_DGL", "concepts.json"), "w", encoding="utf-8") as f:
        json.dump({"trained": seen_c, "holdout": hold}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
