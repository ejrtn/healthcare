"""대화 모드(웹 서비스)에서 도구 결과를 보고 다음 행동을 정하는 규칙.

라우터 LoRA는 '질문 하나 → 도구 호출'로 학습했다. 같은 이름의 제품이 여럿이거나 이름을 못 찾았을 때
어떻게 할지는 배우지 않았으므로, 그 판단은 여기서 코드로 한다 (의약품은 엉뚱한 제품으로 답하는 것이 가장 위험).

찾았다고 보는 것은 문자 매칭뿐이다: 핵심 이름이 똑같음 / 입력 안에 제품 핵심 이름이 통째로 있음 /
그 이름으로 시작하는 제품이 하나뿐. 이름 점수·오타 비교로 짐작해 진행하지 않는다.

  search_leaflet 결과
    문자 매칭으로 한 제품       → 그대로
    이름으로 시작하는 제품 여럿 → 되묻기 (예: '타이레놀' → 500mg 정 / 8시간 서방정 / 콜드 …)
    성분 이름                   → 그 성분이 든 제품 중에서 되묻기
    그 밖(오타 등)              → 비슷한 이름 후보를 보여 주고 되묻기, 후보도 없으면 못 찾음
  되묻기에는 사용자가 후보를 고르거나 이름을 다시 쓴다 → 다시 문자 매칭.
  '모르겠어'류의 답이거나 MAX_ASKS번을 넘기면 '찾지 못했습니다'로 끝낸다 (src/service.py).
  check_interaction 결과
    성분이 다른 제품 여럿    → 모두 확인한 결과를 보여 주고, 제품을 좁힐 수 있게 되묻기(막지 않음)

평가(kaggle/e2e_gen.py)는 이 규칙 없이 돈다 → 지금까지의 점수와 그대로 비교된다.
"""
import difflib
import re

from retrievers import _NON_WORD

MAX_OPTIONS = 8
TYPO_CUTOFF = 0.75   # 되묻기 후보로 보여 줄 비슷한 이름의 difflib 비율 하한 (4~8글자에서 1글자 다름 ≈ 0.75~0.9)
MAX_ASKS = 3         # 한 약 이름에 대해 되묻는 최대 횟수
GIVE_UP = re.compile(r"모르겠|몰라|모름|없어|없네|아니|아냐|그만|취소")

PRONOUN = re.compile(r"(이것|이거|그것|그거|이\s?약|그\s?약|이\s?제품|그\s?제품)")


def _norm(s):
    return _NON_WORD.sub("", (s or "").lower())


class Resolver:
    def __init__(self, rag, dur):
        self.rag, self.dur = rag, dur
        self.name_of = {seq: rag.chunks[idx[0]]["item_name"] for seq, idx in rag.ret.by_item.items()}
        self.core_of = dict(zip(rag.ret.items, rag.ret.cores))
        self.by_core = {}
        for seq, c in self.core_of.items():
            self.by_core.setdefault(c, []).append(seq)
        # 성분 → 설명서가 있는 제품 (DUR 품목정보의 성분, 품목기준코드로 연결)
        self.by_ingr = {}
        for seq, p in dur.products.items():
            if seq in self.name_of:
                for m in p["materials"]:
                    self.by_ingr.setdefault(_norm(m), []).append(seq)

    def _names(self, seqs):
        seqs = sorted(set(seqs), key=lambda s: len(self.name_of[s]))
        return [self.name_of[s] for s in seqs[:MAX_OPTIONS]], len(set(seqs))

    def leaflet(self, name):
        """약 이름 하나 → {status, ...}   status: found / ambiguous / ingredient / suggest / none
        found는 문자 매칭일 때만. name: 뒤 단어를 떼고 맞췄으면 실제로 맞춘 이름"""
        seq, m = self.rag.find_by_name(name)
        how = m["how"]
        q = _norm(name)
        # 같은 이름, 또는 제품 이름 + 덧붙인 말('에르도스캡슐 가래'). 앞에 다른 글자가 붙은 포함('콜뒤원콜드시럽'⊃'원콜드시럽')은 오타일 수 있어 되묻는다
        if how == "exact" or (how == "contains" and q.startswith(self.core_of.get(seq, "\0"))):
            return {"status": "found", "seq": seq}
        if how == "contains":
            seq, how = None, "score"
        if how == "prefix":
            seqs = [s for s, c in self.core_of.items() if len(q) >= 2 and c.startswith(q)]
            if len(seqs) <= 1:
                return {"status": "found", "seq": seq}
            names, n = self._names(seqs)
            return {"status": "ambiguous", "options": names, "total": n}
        ingr = {s for k, v in self.by_ingr.items() if len(q) >= 3 and (k == q or k.startswith(q)) for s in v}
        if ingr:  # 그 성분만 든 제품 먼저, 다음 이름 짧은 순
            seqs = sorted(ingr, key=lambda s: (len(self.dur.products[s]["materials"]) > 1, len(self.name_of[s])))
            return {"status": "ingredient", "options": [self.name_of[s] for s in seqs[:MAX_OPTIONS]], "total": len(seqs)}
        if " " in name.strip():
            # 라우터가 이름 뒤에 다른 말을 붙인 경우 ('타이레놀 아이') → 뒤 단어를 떼고 다시 문자 매칭
            short = name.strip().rsplit(" ", 1)[0]
            d = self.leaflet(short)
            if d["status"] == "found":
                # 뗀 단어가 제품 이름의 나머지와 비슷하면 이름의 일부(오타)다 ('노즈원큐 나잘스프레시' → 나잘스프레이) → 고치지 않고 되묻는다
                word, rest = _norm(name.strip().rsplit(" ", 1)[1]), self.core_of[d["seq"]][len(_norm(short)):]
                if word and rest and difflib.SequenceMatcher(None, word, rest[:len(word)]).ratio() >= 0.5:
                    return {"status": "suggest", "options": [self.name_of[d["seq"]]], "total": 1}
            if d["status"] != "none":
                return {**d, "name": d.get("name", short)}
        # 문자 매칭 실패 → 비슷한 이름을 후보로만 보여 준다 (진행하지 않음)
        sim = {}
        if len(q) >= 3:
            for c, ss in self.by_core.items():
                r = max(difflib.SequenceMatcher(None, q, c).ratio(), difflib.SequenceMatcher(None, q, c[:len(q)]).ratio())
                if r >= TYPO_CUTOFF:
                    for s in ss:
                        sim[s] = r
        if how == "score" and seq:  # 이름 글자 점수로 가장 가까운 제품도 후보에 (맨 앞은 아님)
            sim.setdefault(seq, TYPO_CUTOFF)
        if sim:
            seqs = sorted(sim, key=lambda s: (-sim[s], len(self.name_of[s])))
            return {"status": "suggest", "options": [self.name_of[s] for s in seqs[:MAX_OPTIONS]], "total": len(seqs)}
        return {"status": "none"}


def rewrite(question, old, new):
    """되묻기 답을 고르면: 질문 속 약 이름을 고른 제품 이름으로 바꾼 새 질문"""
    if old and old in question:
        return question.replace(old, new, 1)
    return f"{new} {question}"


def last_product(context):
    """이전 대화에서 가장 최근에 찾은 제품 하나 (여럿이면 None → 지시어를 바꾸지 않음)"""
    for turn in reversed(context or []):
        names = [r.get("product") for r in turn.get("results", []) if r.get("tool") == "search_leaflet" and r.get("product")]
        for r in turn.get("results", []):
            if r.get("tool") == "check_interaction":
                names += [d.get("product") or d.get("input") for d in r.get("drugs", [])]
        if names:
            return names[0] if len(set(names)) == 1 else None
    return None


def resolve_pronoun(question, context):
    """'이거랑 아스피린 같이 먹어도 돼?' → '훼리폴엠캡슐랑 아스피린 …' (이전 대화에 제품이 하나일 때만)"""
    p = last_product(context)
    if p and PRONOUN.search(question):
        return PRONOUN.sub(p, question, count=1), p
    return question, None
