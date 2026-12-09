"""DUR 병용금기 도구: 약 이름 여러 개 → 성분으로 바꿈 → 성분 병용금기 표에서 쌍을 찾음.

데이터 (data/raw, 원본 그대로)
  ingr_combo : 성분 병용금기 1,839쌍 (DEL_YN='삭제' 68쌍은 뺌)
  dur_list   : DUR 품목 23,505개 — 제품명 → 성분(MATERIAL_NAME)
  easy       : e약은요 4,741개 — 설명서 제품 (성분이 없어 dur_list와 품목기준코드로 연결)

이름 → 성분
  1) 성분 이름을 그대로 쓴 경우 (예: '이부프로펜')
  2) 제품 이름: 핵심 이름(괄호·용량 앞부분)이 입력에 통째로 들어 있는 제품 중 가장 긴 것 → 그 제품의 성분
  3) 제품명 괄호 속 성분 (예: '부루펜정(이부프로펜)')
병용금기 성분 이름이 제품 성분 이름 안에 들어 있으면 같은 성분으로 본다 (예: 나프록센 ⊂ 나프록센나트륨).

한계: 복합 성분 금기(MIX가 있는 줄)는 짝 성분이 함께 있을 때만 해당되지만, 여기서는 주 성분만 보고 알린다
(놓치는 것보다 더 알리는 쪽). 표에 없다는 것은 '같이 먹어도 안전하다'가 아니라 'DUR 병용금기 목록에 없다'는 뜻.
"""
import glob
import itertools
import json
import os
import re

from datago import ROOT, unwrap
from retrievers import name_core

RAW = os.path.join(ROOT, "data", "raw")
_NON_WORD = re.compile(r"[^0-9a-z가-힣]")


def _load(name):
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, name, "page_*.json"))):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        body = d.get("body", d)
        rows += unwrap(body["items"])
    return rows


def _norm(s):
    return _NON_WORD.sub("", (s or "").lower())


def _materials(material_name):
    """'에페드린염산염,,40,밀리그램,KP,/…' → ['에페드린염산염', …]"""
    return [m.split(",")[0].strip() for m in (material_name or "").split("/") if m.split(",")[0].strip()]


class Dur:
    def __init__(self):
        combo = [c for c in _load("ingr_combo") if c["DEL_YN"] == "정상"]
        self.pairs = {}
        for c in combo:
            a, b = c["INGR_KOR_NAME"].strip(), c["MIXTURE_INGR_KOR_NAME"].strip()
            self.pairs.setdefault(frozenset((a, b)), []).append(
                {"a": a, "b": b, "reason": (c["PROHBT_CONTENT"] or "").strip(),
                 "a_with": c["MIX"] or "", "b_with": c["MIXTURE_MIX"] or "", "notified": c["NOTIFICATION_DATE"]})
        self.combo_ingr = sorted({i for p in self.pairs for i in p}, key=len, reverse=True)
        # 제품: dur_list(성분 있음) + easy(설명서 제품, 같은 품목기준코드면 성분 연결)
        self.products = {}
        for d in _load("dur_list"):
            self.products.setdefault(d["ITEM_SEQ"], {"name": d["ITEM_NAME"], "materials": _materials(d["MATERIAL_NAME"])})
        for e in _load("easy"):
            p = self.products.setdefault(e["itemSeq"], {"name": e["itemName"], "materials": []})
            p["name"] = e["itemName"]
            if not p["materials"]:  # 괄호 속 성분
                p["materials"] = [m for m in re.findall(r"\(([^()]+)\)", e["itemName"]) if not re.search(r"\d", m)]
        self.cores = sorted(((name_core(p["name"]), seq) for seq, p in self.products.items() if len(name_core(p["name"])) >= 2),
                            key=lambda x: len(x[0]), reverse=True)

    def combo_names(self, materials):
        """제품 성분 이름들 → 병용금기 표의 성분 이름들"""
        out = []
        for m in materials:
            nm = _norm(m)
            for i in self.combo_ingr:
                if _norm(i) and _norm(i) in nm and i not in out:
                    out.append(i)
                    break
        return out

    def resolve(self, name):
        """약 이름 하나 → {input, product, materials, ingredients(병용금기 표 기준)}"""
        q = _norm(name)
        for i in self.combo_ingr:  # 1) 성분 이름 그대로
            if _norm(i) == q:
                return {"input": name, "product": None, "materials": [i], "ingredients": [i]}
        for core, seq in self.cores:  # 2) 제품 핵심 이름이 입력에 통째로 있음 (긴 것 우선)
            if core in q:
                p = self.products[seq]
                return {"input": name, "product": p["name"], "item_seq": seq, "materials": p["materials"],
                        "ingredients": self.combo_names(p["materials"])}
        if len(q) >= 2:  # 2-2) 줄여 부른 이름: 제품 핵심 이름이 입력으로 시작함 (예: '타이레놀' → '타이레놀정500밀리그람…')
            seqs = [seq for core, seq in self.cores if core.startswith(q)]
            groups = {}
            for seq in seqs:  # 성분 구성이 같은 제품끼리 묶음
                groups.setdefault(tuple(sorted(self.products[seq]["materials"])), []).append(seq)
            if len(groups) == 1:
                seq = min(seqs, key=lambda s: len(self.products[s]["name"]))
                p = self.products[seq]
                return {"input": name, "product": p["name"], "item_seq": seq, "materials": p["materials"],
                        "ingredients": self.combo_names(p["materials"])}
            if groups:  # 성분이 다른 제품이 여러 개 → 하나로 정하지 않고 모두 확인 (놓치지 않는 쪽)
                mats = sorted({m for g in groups for m in g})
                return {"input": name, "product": None, "ambiguous": sorted({self.products[s]["name"] for s in seqs})[:8],
                        "materials": mats, "ingredients": self.combo_names(mats)}
        for i in self.combo_ingr:  # 3) 입력 안에 성분 이름이 들어 있음 (예: '아스피린 프로텍트')
            if len(i) >= 3 and _norm(i) in q:
                return {"input": name, "product": None, "materials": [i], "ingredients": [i]}
        return {"input": name, "product": None, "materials": [], "ingredients": []}

    def check(self, names):
        """약 이름 목록 → 병용금기 결과. 도구 출력 그대로 LLM에 넘긴다."""
        resolved = [self.resolve(n) for n in names]
        found = []
        for x, y in itertools.combinations(resolved, 2):
            for a in x["ingredients"]:
                for b in y["ingredients"]:
                    for rule in self.pairs.get(frozenset((a, b)), []):
                        f = {"drug_1": x["input"], "drug_2": y["input"], "ingredient_1": a, "ingredient_2": b,
                             "reason": rule["reason"]}
                        if f not in found:
                            found.append(f)
        return {"drugs": resolved, "contraindicated": found,
                "not_resolved": [r["input"] for r in resolved if not r["materials"]],
                "note": "DUR 성분 병용금기 목록 기준. 목록에 없다고 같이 먹어도 안전하다는 뜻은 아니다."}
