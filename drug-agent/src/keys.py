"""도구 결과 → 문장 key 목록.

설명서는 문장 하나, DUR은 금기 성분 쌍 하나가 key 하나다.
  설명서: "<item_seq>:<항목>:<번호>"   예) 201108895:주의사항:3
  DUR:    "DUR:<성분1>|<성분2>"         (성분 이름 정렬)
key는 데이터에서만 정해지므로 평가 정답, 모델 입력(B·C 방식), 답변 채점이 모두 같은 key를 쓴다.
문장 나누기는 채점기(scripts/eval_final_answers.py)와 같은 규칙.
"""
import re

SPLIT = re.compile(r"(?<=[다오요]\.)\s*|(?<=\.)\s+|\n")


def split_sentences(text):
    return [s.strip() for s in SPLIT.split(text or "") if s and len(s.strip()) >= 2]


def leaflet_units(leaflet):
    """설명서 → [{key, section, item, text}] (항목 순서, 항목 안 문장 순서)"""
    if not leaflet:
        return []
    out = []
    for sec, text in leaflet["sections"].items():
        for i, s in enumerate(split_sentences(text)):
            out.append({"key": f"{leaflet['item_seq']}:{sec}:{i}", "section": sec, "item": leaflet["item_name"],
                        "text": s})
    return out


def dur_key(row):
    a, b = sorted((row["ingredient_1"], row["ingredient_2"]))
    return f"DUR:{a}|{b}"


def dur_units(result):
    """check_interaction 결과 → [{key, section, text}] (금기 성분 쌍마다 하나)"""
    out, seen = [], set()
    for f in result.get("contraindicated", []):
        k = dur_key(f)
        if k in seen:
            continue
        seen.add(k)
        out.append({"key": k, "section": "병용금기", "item": "DUR",
                    "text": f"{f['drug_1']}({f['ingredient_1']}) + {f['drug_2']}({f['ingredient_2']}): {f['reason']}"})
    return out


def units(results):
    """도구 결과 목록 → 모든 key 단위 (같은 key는 한 번만)"""
    out, seen = [], set()
    for r in results:
        us = leaflet_units(r.get("leaflet")) if r.get("tool") == "search_leaflet" else \
            dur_units(r) if r.get("tool") == "check_interaction" else []
        for u in us:
            if u["key"] not in seen:
                seen.add(u["key"])
                out.append(u)
    return out


# ── 방식 B·C: 모델은 문장 번호만 고르고, 화면에 보일 문장은 코드가 원문에서 꺼낸다 ──
SELECT_PROMPT = """너는 약 설명서와 병용금기(DUR) 문장 목록에서, 질문에 답하는 데 필요한 문장의 번호를 고르는 역할이다.
- 질문에 답이 되는 문장을 빠짐없이 모두 고른다.
- 질문의 조건(나이, 임신·수유, 병, 함께 먹는 약·음식 등)에 해당하는 금지·중지·상의 문장은 반드시 고른다.
- 질문과 관계없는 문장은 고르지 않는다.
- 문장을 고쳐 쓰거나 설명하지 말고, 고른 문장 앞의 번호(S와 숫자)만 쉼표로 이어 쓴다.
- 번호는 [문장] 목록에 실제로 있는 것만 쓴다.
- 해당하는 문장이 없으면 '없음'이라고만 쓴다."""

WIDE_PROMPT = """너는 약 설명서와 병용금기(DUR) 문장 목록에서, 질문과 관련이 있을 수 있는 문장의 번호를 넓게 고르는 역할이다.
- 질문에 답이 될 수 있는 문장, 질문의 조건(나이, 임신·수유, 병, 함께 먹는 약·음식 등)과 관련된 문장을 모두 고른다.
- 빠뜨리는 것보다 조금 더 고르는 것이 낫다. 다음 단계에서 다시 추린다.
- 문장을 고쳐 쓰거나 설명하지 말고, 고른 문장 앞의 번호(S와 숫자)만 쉼표로 이어 쓴다.
- 번호는 [문장] 목록에 실제로 있는 것만 쓴다.
- 관련된 문장이 하나도 없으면 '없음'이라고만 쓴다."""

RERANK_PROMPT = SELECT_PROMPT.replace("문장 목록에서", "후보 문장 목록에서")

MAX_LIST_CHARS = 7000
_SEL = re.compile(r"S\s?(\d+)")


def keyed_messages(question, us, prompt, idx=None):
    """문장 목록(번호 = us 안의 순서) + 질문 → 대화. idx를 주면 그 번호들만 보여 준다(번호는 그대로).
    → (messages, 보여 준 번호 목록, 길이 제한으로 잘렸는지)"""
    idx = list(range(len(us))) if idx is None else idx
    lines, shown, size, cut = [], [], 0, False
    for i in idx:
        u = us[i]
        line = f"S{i} [{u['item']} | {u['section']}] {u['text']}"
        if size + len(line) > MAX_LIST_CHARS:
            cut = True
            break
        lines.append(line)
        shown.append(i)
        size += len(line) + 1
    body = "\n".join(lines) if lines else "없음"
    return ([{"role": "system", "content": prompt},
             {"role": "user", "content": f"[문장]\n{body}\n\n[질문]\n{question}"}], shown, cut)


def parse_selection(text, shown):
    """모델 출력 → (고른 번호 목록, 목록에 없는 번호 수). 'S번호, S번호' 형식, '없음'이면 빈 목록."""
    ok, bad = [], 0
    for m in _SEL.finditer(text):
        i = int(m.group(1))
        if i in shown:
            if i not in ok:
                ok.append(i)
        else:
            bad += 1
    return ok, bad
