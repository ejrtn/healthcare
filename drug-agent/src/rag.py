"""RAG: 질문 → 제품 찾기 → 그 제품 설명서 전체를 근거로 LLM 프롬프트 만들기.

검색 평가에서 알게 된 것: 항목(효능/주의사항 …)은 질문만으로 정해지지 않지만, 제품은 98% 맞힌다.
한 제품 설명서는 짧으므로 항목을 고르지 않고 설명서 전체를 넘긴다.
제품을 못 찾으면(이름이 질문에 없고 이름 점수도 낮음) 설명서 없이 넘겨 '찾을 수 없음'을 말하게 한다.
"""
import re

import numpy as np

from corpus import SECTIONS
from retrievers import _NON_WORD, TwoStage

_FORM = re.compile(r"(정|액|내복액|캡슐|연질캡슐|시럽|산|과립|겔|크림|연고|패취|플라스타|카타플라스마|스프레이|점안액|좌제)")
MATCH_MIN_SCORE = 15.0  # 이름 글자 n-gram 점수 하한 (평가 질문 200 + 거절 질문 30을 보고 정함)
SECTION_ORDER = [ko for _, ko in SECTIONS]
DISCLAIMER = "※ 이 답변은 의약품 설명서 정보이며, 진단이나 처방을 대신하지 않습니다. 증상이 계속되면 의사·약사와 상담하세요."

# 이전 버전(v1, v2)의 문구와 결과는 PLAN.md '답변 프롬프트 기록'에 있다.
PROMPT_VERSION = "v4"
SYSTEM_PROMPT = """약 설명서를 찾아주는 도우미다.
데이터를 그대로 들고 와서 답변을 해야 한다.
절대 임의로 답변을 바꾸면 안 되고, 데이터 있는 그대로 답을 해야 한다.
데이터가 없거나 데이터에 없는 내용이면, 없다고만 말한다."""


class Rag:
    def __init__(self, chunks):
        self.chunks = chunks
        self.ret = TwoStage(chunks)

    def find_product(self, question):
        """→ (item_seq 또는 None, 근거 정보). 이름 통째 포함 또는 점수 ≥ MATCH_MIN_SCORE 일 때만 찾음으로 본다."""
        q = _NON_WORD.sub("", question.lower())
        s = self.ret.names.scores(question)
        exact = [(len(c), i) for i, c in enumerate(self.ret.cores) if len(c) >= 3 and c in q]
        if exact:
            i = max(exact)[1]
            return self.ret.items[i], {"how": "exact", "score": float(s[i])}
        i = int(np.argmax(s))
        if s[i] >= MATCH_MIN_SCORE:
            return self.ret.items[i], {"how": "score", "score": float(s[i])}
        return None, {"how": "none", "score": float(s[i])}

    def find_by_name(self, name):
        """약 이름 하나(Agent 도구 인자) → (item_seq 또는 None, 근거 정보).
        질문 전체용 find_product와 달리, 줄여 부른 이름('부루펜')도 찾도록 '제품 핵심 이름이 입력으로 시작'을 먼저 본다."""
        q = _NON_WORD.sub("", name.lower())
        same = [i for i, c in enumerate(self.ret.cores) if c == q]
        if same:  # 1) 핵심 이름이 입력과 똑같음
            return self.ret.items[same[0]], {"how": "exact"}
        # 2) 제품 핵심 이름이 입력으로 시작 (입력이 더 구체적일 수 있으므로 '통째 포함'보다 먼저:
        #    '타세놀8시간이알서방정325' → 325밀리그램 제품, 더 짧은 '타세놀8시간이알서방정'(650) 아님)
        #    입력 바로 뒤가 제형(정·액·캡슐…)이면 기본 제품으로 먼저, 그다음 짧은 이름 순 ('타이레놀' → 타이레놀정 > 타이레놀콜드)
        starts = sorted((not _FORM.match(c[len(q):]), len(c), i) for i, c in enumerate(self.ret.cores)
                        if len(q) >= 2 and c.startswith(q))
        starts = [(n, i) for _, n, i in starts]
        if starts:  # 다른 후보도 알려 준다
            names = [self.chunks[self.ret.by_item[self.ret.items[i]][0]]["item_name"] for _, i in starts[:5]]
            return self.ret.items[starts[0][1]], {"how": "prefix", "candidates": names}
        # 3) 핵심 이름이 입력 안에 통째로 들어 있음 (입력에 다른 말이 붙은 경우), 긴 것 우선
        exact = [(len(c), i) for i, c in enumerate(self.ret.cores) if len(c) >= 3 and c in q]
        if exact:
            return self.ret.items[max(exact)[1]], {"how": "contains"}
        return self.find_product(name)

    def context(self, item_seq):
        if item_seq is None:
            return None
        parts = sorted((self.chunks[i] for i in self.ret.by_item[item_seq]),
                       key=lambda c: SECTION_ORDER.index(c["section"]))
        return {"item_seq": item_seq, "item_name": parts[0]["item_name"],
                "sections": {c["section"]: c["text"] for c in parts},
                "chunk_ids": [c["chunk_id"] for c in parts]}

    def messages(self, question, ctx):
        if ctx is None:
            doc = "[설명서]\n없음"
        else:
            body = "\n\n".join(f"## {sec}\n{text}" for sec, text in ctx["sections"].items())
            doc = f"[설명서] 제품명: {ctx['item_name']}\n\n{body}"
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{doc}\n\n[질문]\n{question}"}]

    def build(self, question):
        seq, match = self.find_product(question)
        ctx = self.context(seq)
        return {"match": match, "context": ctx, "messages": self.messages(question, ctx)}
