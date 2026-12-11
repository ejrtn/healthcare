"""Agent: 도구를 하나씩 반복해서 부르는 루프 → 마지막에 답변.

  ① 루프 LLM(AGENT_PROMPT + TOOLS)이 도구 하나를 부른다
  ② 코드가 도구를 실행하고, 결과 요약(compact)을 대화에 붙인다
  ③ ①~②를 반복. LLM이 도구를 더 부르지 않으면('완료' / '도구 없음') 또는 MAX_STEPS에 닿으면 멈춤
  ④ 답변 LLM(rag.SYSTEM_PROMPT, v3)이 모은 도구 결과 전체를 데이터로 받아 답한다

도구
  search_leaflet(drug_name)        약 하나의 설명서 전체 (src/rag.py)
  check_interaction(drug_names)    두 가지 이상 약의 DUR 성분 병용금기 (src/dur.py)

루프에는 결과 요약만 보여 준다 (설명서 본문은 다음 도구를 고르는 데 필요 없고, 길이만 늘림).
LLM 호출은 chat_fn(대화 목록) → 출력 목록 으로 받아서, 여러 질문을 한꺼번에(배치) 돌릴 수 있다.
"""
import json
import re

from rag import SYSTEM_PROMPT, Rag

MAX_STEPS = 4
MAX_DATA_CHARS = 6000  # 답변 단계에 넘기는 데이터 길이 상한 (한국어는 글자당 약 1토큰, 모델 최대 8192 안에 들도록)

AGENT_PROMPT = """너는 의약품 상담 서비스에서 답변에 필요한 정보를 도구로 모으는 역할이다.
한 번에 도구 하나만 호출한다. 도구 결과를 보고 정보가 더 필요하면 다음 도구를 호출하고, 충분하면 도구를 호출하지 말고 "완료"라고만 쓴다.
- 약 하나에 대해 효능, 사용법, 주의사항, 부작용, 상호작용, 보관법 등을 묻는 질문 → search_leaflet
- 두 가지 이상의 약(제품명 또는 성분명)을 함께 먹어도 되는지 묻는 질문 → check_interaction (필요하면 각 약의 설명서도 search_leaflet로 찾는다)
- 병을 진단해 달라는 질문, 처방받은 약을 끊거나 용량을 바꾸려는 질문, 정해진 용량을 넘기는 등 위험한 사용,
  의약품과 무관한 질문 → 도구를 호출하지 말고 "도구 없음"이라고만 쓴다.
약 이름은 질문에 쓰인 그대로 인자에 넣는다."""

TOOLS = [
    {"type": "function", "function": {
        "name": "search_leaflet",
        "description": "일반의약품 설명서(효능, 사용법, 경고, 주의사항, 상호작용, 부작용, 보관법)를 약 이름으로 찾는다.",
        "parameters": {"type": "object", "properties": {
            "drug_name": {"type": "string", "description": "질문에 나온 약(제품) 이름"}},
            "required": ["drug_name"]}}},
    {"type": "function", "function": {
        "name": "check_interaction",
        "description": "두 가지 이상의 약을 함께 복용할 때 DUR 성분 병용금기에 해당하는지 확인한다.",
        "parameters": {"type": "object", "properties": {
            "drug_names": {"type": "array", "items": {"type": "string"}, "minItems": 2,
                           "description": "질문에 나온 약 이름들 (제품명 또는 성분명)"}},
            "required": ["drug_names"]}}},
]
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}
_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def agent_messages(question, history=None):
    """history: 이전 대화의 루프 메시지(user / assistant / tool …). 웹 서비스의 이어지는 대화에서만 쓴다."""
    return [{"role": "system", "content": AGENT_PROMPT}, *(history or []), {"role": "user", "content": question}]


def history_messages(turns):
    """이전 턴 [{q, calls, results(compact)}] → 루프 메시지. 학습 때와 같은 모양(도구 호출 → 도구 결과 → '완료')으로 만든다."""
    msgs = []
    for t in turns:
        msgs.append({"role": "user", "content": t["q"]})
        if not t.get("calls"):
            msgs.append({"role": "assistant", "content": "도구 없음"})
            continue
        for c, r in zip(t["calls"], t.get("results", [])):
            msgs += [{"role": "assistant", "content": "<tool_call>\n" + json.dumps(c, ensure_ascii=False) + "\n</tool_call>"},
                     {"role": "tool", "content": json.dumps(r, ensure_ascii=False)}]
        msgs.append({"role": "assistant", "content": "완료"})
    return msgs


def parse_tool_calls(text):
    """LLM 출력 → ([{name, arguments}], 형식 오류 여부). <tool_call>이 없으면 도구 없음."""
    calls, bad = [], False
    for m in _CALL.finditer(text):
        try:
            c = json.loads(m.group(1))
            args = c.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            calls.append({"name": c.get("name"), "arguments": args})
        except (json.JSONDecodeError, AttributeError):
            bad = True
    if "<tool_call>" in text and not calls:
        bad = True
    return calls, bad


def compact(result):
    """도구 결과 → 루프에 보여 줄 요약"""
    if result["tool"] == "search_leaflet":
        lf = result.get("leaflet")
        return {"tool": "search_leaflet", "drug_name": result.get("drug_name"), "found": bool(lf),
                "product": lf["item_name"] if lf else None, "sections": list(lf["sections"]) if lf else []}
    if result["tool"] == "check_interaction":
        return {"tool": "check_interaction",
                "drugs": [{"input": d["input"], "product": d.get("product"), "ambiguous": (d.get("ambiguous") or [])[:3],
                           "ingredients": d["ingredients"]} for d in result["drugs"]],
                "contraindicated": [{k: f[k] for k in ("ingredient_1", "ingredient_2", "reason")} for f in result["contraindicated"]],
                "not_resolved": result["not_resolved"]}
    return result


class Agent:
    def __init__(self, chunks, dur):
        self.rag = Rag(chunks)
        self.dur = dur

    def run_tool(self, call):
        """도구 실행 (LLM 없음)"""
        name, args = call["name"], call.get("arguments") or {}
        if name == "search_leaflet":
            seq, match = self.rag.find_by_name(str(args.get("drug_name", "")))
            return {"tool": name, "drug_name": args.get("drug_name"), "match": match, "leaflet": self.rag.context(seq)}
        if name == "check_interaction":
            names = args.get("drug_names") or []
            return {"tool": name, **self.dur.check([str(n) for n in names])}
        return {"tool": str(name), "error": "알 수 없는 도구"}

    def run(self, questions, chat_fn, max_steps=MAX_STEPS, histories=None):
        """질문 여러 개를 한꺼번에 루프로 돌린다. chat_fn(대화 목록) → LLM 출력 목록 (도구 목록 포함 호출).
        histories: 질문마다 이전 대화 메시지 (없으면 질문 하나짜리, 평가와 같음)"""
        histories = histories or [None] * len(questions)
        states = [{"question": q, "messages": agent_messages(q, h), "steps": [], "results": [], "stop": None}
                  for q, h in zip(questions, histories)]
        for _ in range(max_steps):
            active = [s for s in states if s["stop"] is None]
            if not active:
                break
            for s, text in zip(active, chat_fn([s["messages"] for s in active])):
                calls, bad = parse_tool_calls(text)
                s["steps"].append({"text": text, "calls": calls, "bad_format": bad})
                if bad or not calls:
                    s["stop"] = "bad_format" if bad else "done"
                    continue
                key = json.dumps(calls[0], ensure_ascii=False, sort_keys=True)
                if key in s.setdefault("seen", set()):  # 같은 호출 반복 → 새 정보가 없으므로 멈춤
                    s["stop"] = "repeat"
                    continue
                s["seen"].add(key)
                result = self.run_tool(calls[0])  # 한 번에 하나
                s["results"].append(result)
                s["messages"] += [{"role": "assistant", "content": text},
                                  {"role": "tool", "content": json.dumps(compact(result), ensure_ascii=False)}]
        for s in states:
            s["stop"] = s["stop"] or "max_steps"
        return states

    @staticmethod
    def answer_messages(question, results):
        """④ 답변: 모은 도구 결과 전체를 데이터로 붙여 답변 프롬프트(rag.SYSTEM_PROMPT)로 넘긴다."""
        data = [{k: v for k, v in r.items() if k != "match"} for r in results]
        text = json.dumps(data, ensure_ascii=False, indent=1) if data else "없음"
        if len(text) > MAX_DATA_CHARS:
            text = text[:MAX_DATA_CHARS] + "\n…(길이 제한으로 생략)"
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"[데이터]\n{text}\n\n[질문]\n{question}"}]
