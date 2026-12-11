"""서비스 파이프라인: 질문 하나 → 라우터 → 도구 → 번호 고르기(B) → 나이 규칙 → 원문 문장 답변.

  ① 라우터  Qwen2.5-3B + router_lora_v1 이 Agent 루프로 도구를 고른다 (src/agent.py)
  ② 도구    설명서 검색 / DUR 병용금기 — 코드가 실행
  ③ 고르기  같은 3B + select_DG_lora_v1 이 문장 번호만 고른다 (src/keys.py SELECT_PROMPT)
  ④ 나이    질문 나이와 겹치는 나이 금지·상의 문장을 코드가 더한다 (src/age.py)
  ⑤ 답변    고른 문장을 원문 그대로 금지·중지 / 상의 / 참고로 묶어 보여 준다 (모델이 문장을 쓰지 않음)

모델은 llama.cpp의 llama-server(내장 GPU Vulkan, 없으면 CPU)로 돌린다. 베이스 3B(Q8_0 GGUF) 하나에 LoRA 두 개를 올려 두고
요청마다 어떤 어댑터를 켤지 고른다. 둘 다 끄면 학습 전 3B와 비교할 수 있다.
  (PyTorch bf16 CPU는 초당 약 4토큰이라 문장 목록 1,500토큰에 6분 → 쓰지 않음)
프롬프트는 HF 토크나이저의 채팅 템플릿으로 만들고 토큰 번호를 그대로 넘긴다 → Kaggle 평가(kaggle/e2e_gen.py, vLLM)와
같은 입력, 같은 탐욕 생성. 다른 점은 가중치가 Q8_0으로 양자화된 것뿐이다.
GGUF 만들기·서버 바이너리 위치는 app/server.py 맨 위 설명.
"""
import os
import re
import threading
import subprocess
import time

import requests
from transformers import AutoTokenizer

from age import age_keys
from agent import TOOLS, Agent, compact, history_messages
from clarify import GIVE_UP, MAX_ASKS, Resolver, resolve_pronoun, rewrite
from corpus import load_chunks
from datago import ROOT
from dur import Dur
from keys import SELECT_PROMPT, keyed_messages, leaflet_units, parse_selection, units
from rag import DISCLAIMER

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")  # 토크나이저(채팅 템플릿)
GGUF = os.path.join(ROOT, "models", "gguf")
BASE_GGUF = os.path.join(GGUF, "qwen2.5-3b-instruct-q8_0.gguf")
ADAPTERS = {"router": os.path.join(GGUF, "router_lora_v1.gguf"),  # 순서 = llama-server의 LoRA id
            "select": os.path.join(GGUF, os.environ.get("SELECT_LORA", "select_DG_lora_v1") + ".gguf")}
LLAMA_DIR = os.path.join(ROOT, "models", "llama_cpp")
LLAMA_BIN = os.environ.get("LLAMA_BIN") or next(
    (p for p in (os.path.join(LLAMA_DIR, d, "llama-server.exe") for d in ("bin_vulkan", "bin_cpu")) if os.path.exists(p)),
    os.path.join(LLAMA_DIR, "bin_cpu", "llama-server.exe"))
LLAMA_PORT = int(os.environ.get("LLAMA_PORT", 8081))

# 채점기(scripts/eval_final_answers.py PROHIBIT)와 같은 금지 표현 + 상의 표현
PROHIBIT = re.compile(r"지\s?마십시오|지\s?마세요|하지 말|피하십시오|중지하|중단하|안 됩니다|안 돼요|금기")
CONSULT = re.compile(r"상의|상담|지시")
MAX_TURNS = 2  # 이어지는 대화에서 라우터에 붙이는 이전 턴 수
NO_TOOL = ("이 서비스는 일반의약품 설명서와 병용금기 정보만 찾아 드립니다. 진단, 처방약 변경, 정해진 용량을 넘는 사용, "
           "의약품과 관계없는 질문에는 답하지 않습니다. 의사·약사와 상담하세요.")


def kind_of(text, key):
    if key.startswith("DUR:") or PROHIBIT.search(text):
        return "금지·중지"
    if CONSULT.search(text):
        return "상의"
    return "참고"


class Pipeline:
    def __init__(self):
        self.agent = Agent(load_chunks(), Dur())
        self.resolver = Resolver(self.agent.rag, self.agent.dur)
        self.tok = self.proc = None
        self.url = f"http://127.0.0.1:{LLAMA_PORT}"
        self.lock = threading.Lock()
        self.status = {"state": "loading", "error": None, "load_sec": None}

    # ── 모델 (llama-server를 자식 프로세스로 띄움) ──
    def load(self):
        """llama-server를 자식 프로세스로 띄우고 준비될 때까지 기다린다 (뒤쪽 스레드에서, Vulkan 25~50초)"""
        try:
            t = time.time()
            self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
            missing = [p for p in (LLAMA_BIN, BASE_GGUF, *ADAPTERS.values()) if not os.path.exists(p)]
            if missing:
                raise FileNotFoundError("없음: " + ", ".join(os.path.relpath(p, ROOT) for p in missing))
            # -fa on, 배치 2048: 입력 읽기(prefill)가 초당 약 130 → 155토큰 (Vulkan).
            # 캐시: llama-server는 지난 프롬프트를 RAM에 보관했다 되살린다(--cache-ram, 기본 8GB). 그래서 라우터의
            # 고정 지시문(약 550토큰)은 질문마다 다시 읽지 않는다. CPU 10문항: 캐시 끔 43.7초 → 기본 12.1초.
            # 라우터·고르기 칸을 나누는 것(-np 2)은 이 캐시 위에서 효과가 없었다(12.0초) → 칸 1개.
            # LLAMA_ARGS: 비교 실험용 추가 인자 (예: "--cache-ram 0")
            cmd = [LLAMA_BIN, "-m", BASE_GGUF, "--port", str(LLAMA_PORT), "--host", "127.0.0.1", "-c", "8192", "-np", "1",
                   "-ngl", os.environ.get("NGL", "99"), "-fa", "on", "-ub", "2048", "-b", "2048",
                   "--lora-init-without-apply", "--lora", ",".join(ADAPTERS.values()),
                   *os.environ.get("LLAMA_ARGS", "").split()]  # --lora는 쉼표로 한 번에
            self.log = open(os.path.join(ROOT, "models", "llama_server.log"), "w", encoding="utf-8")
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT)
            while True:
                if self.proc.poll() is not None:
                    raise RuntimeError("llama-server가 멈췄습니다 (models/llama_server.log)")
                try:
                    if requests.get(self.url + "/health", timeout=2).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            self.status = {"state": "ready", "error": None, "load_sec": round(time.time() - t, 1),
                           "base": os.path.basename(BASE_GGUF), "server": os.path.basename(os.path.dirname(LLAMA_BIN)),
                           "adapters": {k: os.path.basename(v) for k, v in ADAPTERS.items()}}
        except Exception as e:  # 화면에 원인을 보여 준다
            self.status = {"state": "error", "error": f"{type(e).__name__}: {e}", "load_sec": None}

    def leaflet_mentions(self, dur_runs):
        """DUR에서 금기가 없을 때: 각 약의 설명서 문장 중 다른 약의 이름·성분이 나오는 것 → [(제품, 항목, 문장)]"""
        drugs = [d for r in dur_runs for d in r.get("drugs", [])]
        out = []
        for d in drugs:
            seq = d.get("item_seq") or self.agent.rag.find_by_name(d["input"])[0]
            lf = self.agent.rag.context(seq)
            if not lf:
                continue
            others = set().union(*[_terms(o) for o in drugs if o is not d]) if len(drugs) > 1 else set()
            for u in leaflet_units(lf):
                if any(t in u["text"] for t in others):
                    out.append(("direct", lf["item_name"], u["section"], u["text"]))
                elif u["section"] in ("경고", "주의사항", "상호작용") and COMBINE.search(u["text"]):
                    out.append(("general", lf["item_name"], u["section"], u["text"]))
        return out

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def generate(self, messages, adapter, max_new_tokens, tools=None):
        """adapter: 'router' / 'select' / None(학습 전 3B) → (출력, 입력 토큰, 출력 토큰, 초)"""
        text = self.tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)
        ids = self.tok(text)["input_ids"]
        t = time.time()
        r = requests.post(self.url + "/completion", timeout=900, json={
            "prompt": ids, "n_predict": max_new_tokens, "temperature": 0.0, "top_k": 1, "cache_prompt": True,
            "lora": [{"id": i, "scale": 1.0 if name == adapter else 0.0} for i, name in enumerate(ADAPTERS)]})
        r.raise_for_status()
        d = r.json()
        return d["content"], len(ids), d.get("tokens_predicted", 0), time.time() - t

    # ── 질문 하나 ──
    def ask(self, question, router_lora=True, select_lora=True, age_rule=True, gold=None, context=None, conversation=True,
            pending=None):
        """context: 이전 턴 [{q, calls, results}] (화면이 받은 그대로 돌려보냄). conversation=False면 평가와 같은 질문 하나짜리
        pending: 직전 응답이 되물은 것 {question, input, asks} → 이번 입력을 그 답(약 이름 또는 '모르겠어')으로 본다"""
        if self.status["state"] != "ready":
            raise RuntimeError("모델을 아직 불러오는 중입니다")
        with self.lock:  # 모델 서버 하나라 한 번에 한 질문
            return self._ask(question, router_lora, select_lora, age_rule, gold, context or [], conversation,
                             pending if conversation else None)

    def _policy(self, q, results, asks=0):
        """도구 결과를 보고 다음 행동을 정한다 (src/clarify.py) → (되묻기 또는 None, 화면에 보일 기록)
        asks: 같은 약 이름에 대해 이미 되물은 횟수. MAX_ASKS에 닿으면 더 묻지 않고 '찾지 못했습니다'"""
        log = []
        for r in results:
            if r.get("tool") != "search_leaflet":
                continue
            d = self.resolver.leaflet(str(r.get("drug_name") or ""))
            name = d.get("name") or str(r.get("drug_name") or "")  # 뒤 단어를 떼고 맞췄으면 그 이름 (되묻기 답으로 바꿀 부분)
            if d["status"] == "found" and (r.get("leaflet") or {}).get("item_seq") != d["seq"]:
                r["leaflet"] = self.agent.rag.context(d["seq"])  # 뒤 단어를 떼고 정확히 찾음 → 이름 점수로 고른 제품 대신
                log.append(f"'{r.get('drug_name')}' → '{name}'로 다시 찾음 → {r['leaflet']['item_name']}")
            elif d["status"] in ("ambiguous", "ingredient", "suggest") and asks >= MAX_ASKS:
                log.append(f"search_leaflet('{name}') → {d['status']}, 이미 {asks}번 되물음 → 그만 묻고 못 찾음")
                return {"input": name, "kind": "give_up", "blocking": True, "options": [], "text": not_found_text(name)}, log
            elif d["status"] in ("ambiguous", "ingredient", "suggest"):
                text = {"ambiguous": f"'{name}'(으)로 시작하는 제품이 {d['total']}개 있습니다. 어떤 제품인가요?",
                        "ingredient": f"'{name}'은(는) 성분 이름입니다. 이 성분이 든 제품이 {d['total']}개라, 어떤 제품인지 골라 주세요.",
                        "suggest": f"'{name}' 설명서를 찾지 못했습니다. 혹시 이 제품인가요?"}[d["status"]]
                if d["total"] > len(d["options"]):
                    text += f" (그중 {len(d['options'])}개만 보여 드립니다.)"
                log.append(f"search_leaflet('{name}') → {d['status']} {d['total']}개 → 답하기 전에 되묻기")
                text += " 목록에 없으면 제품 이름을 다시 써 주세요."
                return {"input": name, "kind": d["status"], "blocking": True, "text": text,
                        "options": [{"label": o, "question": rewrite(q, name, o)} for o in d["options"]],
                        "pending": {"question": q, "input": name, "asks": asks + 1}}, log
        for r in results:
            for dd in r.get("drugs", []) if r.get("tool") == "check_interaction" else []:
                if dd.get("ambiguous"):
                    log.append(f"check_interaction: '{dd['input']}' 제품 {len(dd['ambiguous'])}개 모두 확인 → 좁힐 수 있게 되묻기")
                    return {"input": dd["input"], "kind": "dur_ambiguous", "blocking": False,
                            "text": f"'{dd['input']}'에 해당하는 제품이 여러 개라 위 결과는 모두 확인한 것입니다. 제품을 고르면 그 제품으로 다시 확인합니다.",
                            "options": [{"label": o.strip(), "question": rewrite(q, dd["input"], o.strip())} for o in dd["ambiguous"]]}, log
        return None, log

    def _ask(self, question, router_lora, select_lora, age_rule, gold, context, conversation, pending):
        context = context[-MAX_TURNS:] if conversation else []
        log, asks, give_up = [], 0, None
        if pending:
            if GIVE_UP.search(question):  # 되묻기에 '모르겠어' → 모델을 부르지 않고 끝낸다
                give_up = {"input": pending["input"], "kind": "give_up", "blocking": True, "options": [],
                           "text": not_found_text(pending["input"])}
                log.append(f"되묻기에 '{question}' → 더 묻지 않고 못 찾음")
            elif is_name_reply(question):  # 약 이름만 다시 씀 → 원래 질문 속 이름을 바꿔 처음부터 다시 (문자 매칭)
                new_q = rewrite(pending["question"], pending["input"], question.strip())
                log.append(f"되묻기에 '{question.strip()}' → 질문을 다시 만듦: {new_q} ({pending['asks']}번째 답)")
                question, asks = new_q, int(pending.get("asks", 1))
        q, pron = resolve_pronoun(question, context) if conversation else (question, None)
        if pron:
            log.append(f"지시어를 이전 대화의 제품으로 바꿈 → {pron}")
        timing = {"route_sec": 0.0, "route_calls": 0, "route_in_tok": 0, "select_sec": 0.0, "select_in_tok": 0}

        def chat_fn(convs):
            outs = []
            for m in convs:
                text, tin, _, sec = self.generate(m, "router" if router_lora else None, 256, tools=TOOLS)
                timing["route_sec"] += sec
                timing["route_calls"] += 1
                timing["route_in_tok"] += tin
                outs.append(text)
            return outs

        if give_up:
            st = {"stop": "done", "steps": [], "results": []}
        else:
            st = self.agent.run([q], chat_fn, histories=[history_messages(context)])[0]
        results = st["results"]
        if conversation and context and not results and st["stop"] == "done" and reuses_previous(st):
            # 라우터가 새 도구 없이 '완료' = 직전 턴에서 찾은 정보로 충분하다는 판단 → 그 도구를 다시 실행해 문장 목록을 만든다
            results = [self.agent.run_tool(c) for c in context[-1]["calls"]]
            st["results"] = results
            log.append("라우터가 새 도구 없이 '완료' → 직전 턴에서 찾은 정보로 답함")
        clarify, more = (give_up, []) if give_up else self._policy(q, results, asks) if conversation else (None, [])
        log += more
        us = [] if clarify and clarify["blocking"] else units(results)
        sel = {"raw": "", "idx": [], "invalid": 0, "cut": False}
        if us:
            msgs, shown, cut = keyed_messages(question, us, SELECT_PROMPT)
            raw, tin, _, sec = self.generate(msgs, "select" if select_lora else None, 160)
            idx, bad = parse_selection(raw, shown)
            sel = {"raw": raw, "idx": idx, "invalid": bad, "cut": cut, "shown": len(shown)}
            timing["select_sec"], timing["select_in_tok"] = sec, tin
        picked = [us[i]["key"] for i in sel["idx"]]
        added = [k for k in (age_keys(question, us) if age_rule else []) if k not in picked]
        chosen = set(picked) | set(added)

        rows = []
        for i, u in enumerate(us):
            rows.append({"n": i, "key": u["key"], "item": u["item"], "section": u["section"], "text": u["text"],
                         "kind": kind_of(u["text"], u["key"]),
                         "by": "model" if u["key"] in picked else "age" if u["key"] in added else None})
        groups = {}
        for r in rows:
            if r["by"]:
                groups.setdefault(r["kind"], []).append(r)

        dur_runs = [r for r in results if r.get("tool") == "check_interaction"]
        if clarify and clarify["blocking"]:
            message = clarify["text"]
        elif not results:
            message = NO_TOOL if st["stop"] == "done" else "도구를 부르지 못했습니다 (라우터 출력 형식 오류)."
        elif dur_runs and not any(u["key"].startswith("DUR:") for u in us):
            message = no_contra_message(dur_runs, self.leaflet_mentions(dur_runs))
        elif not us:
            message = "질문한 약의 설명서나 병용금기 정보를 찾지 못했습니다."
        elif not chosen:
            message = "설명서에서 질문에 해당하는 문장을 찾지 못했습니다."
        else:
            message = None

        # 다음 질문에 붙일 이번 턴 (되물은 턴은 넣지 않음: 고른 제품으로 다시 물으면 그 질문이 들어간다)
        turn = {"q": q, "calls": [], "results": []}
        for r in results:
            c = compact(r)
            if r.get("tool") == "search_leaflet":
                turn["calls"].append({"name": "search_leaflet", "arguments": {"drug_name": c["drug_name"]}})
            elif r.get("tool") == "check_interaction":
                turn["calls"].append({"name": "check_interaction", "arguments": {"drug_names": [d["input"] for d in r["drugs"]]}})
            else:
                continue
            turn["results"].append(c)
        next_context = context if clarify and clarify["blocking"] else (context + [turn])[-MAX_TURNS:]

        out = {"question": question,
               "settings": {"router_lora": router_lora, "select_lora": select_lora, "age_rule": age_rule},
               "conversation": {"on": conversation, "asked": q, "history_turns": len(context), "policy": log,
                                "clarify": clarify, "context": next_context},
               "route": {"stop": st["stop"],
                         "steps": [{"text": s["text"], "calls": s["calls"], "bad_format": s["bad_format"]} for s in st["steps"]],
                         "results": [compact(r) for r in results]},
               "select": sel, "units": rows,
               "answer": {"message": message,
                          "groups": [{"kind": k, "rows": groups[k]} for k in ("금지·중지", "상의", "참고") if k in groups],
                          "disclaimer": DISCLAIMER},
               "timing": {k: round(v, 1) if isinstance(v, float) else v for k, v in timing.items()}}
        if gold:
            out["gold"] = score(gold, rows, chosen)
        return out


def not_found_text(name):
    return (f"'{name}'에 해당하는 약을 찾지 못했습니다. 이 서비스에 설명서가 있는 일반의약품인지, "
            "제품 이름을 확인해 다시 물어 주세요.")


def is_name_reply(text):
    """되묻기에 대한 답이 약 이름 하나인가 (짧고 질문 꼴이 아님). 새 질문이면 되묻기를 버리고 새로 처리"""
    t = text.strip()
    return 0 < len(t) <= 30 and "?" not in t and len(t.split()) <= 3


def reuses_previous(state):
    """첫 출력이 '완료'(도구 없음과 다름): 이전 대화의 결과로 충분하다고 본 것"""
    return bool(state["steps"]) and state["steps"][0]["text"].strip() == "완료"


COMBINE = re.compile(r"함께|병용|같이")  # 다른 약과 함께 쓰는 것에 대한 문장
_SALT = re.compile(r"\s*(브롬화수소산염|염산염|말레산염|황산염|타르타르산염|시트르산염|인산염|나트륨|칼륨|칼슘|수화물|과립|건조엑스).*$")


def _terms(d):
    """약 하나 → 다른 약 설명서에서 찾을 이름·성분 (제품 입력 이름, 성분에서 염 이름을 뗀 것)"""
    ts = {d["input"]}
    for m in d.get("materials") or d.get("ingredients") or []:
        ts.add(_SALT.sub("", m.strip()))
    return {t for t in ts if len(t) >= 2}


def no_contra_message(dur_runs, mentions):
    """병용금기 도구를 불렀는데 금기 쌍이 없을 때: 무엇을 어떤 성분으로 확인했는지, 설명서에 서로에 대한 말이 있는지 알린다"""
    direct = [m[1:] for m in mentions if m[0] == "direct"]
    general = [m[1:] for m in mentions if m[0] == "general"]
    if direct:
        lines = ["DUR 병용금기 목록에는 이 조합이 없습니다. 다만 설명서에 상대 약(성분)이 나오는 문장이 있습니다."]
        lines += [f"· {item} 설명서 [{sec}] {text}" for item, sec, text in direct]
    else:
        lines = ["DUR 병용금기 목록에 이 조합은 없고, 두 약의 설명서에도 상대 약의 이름·성분은 일단 나와 있지 않습니다."]
    if general:
        lines.append("설명서에 있는 '다른 약과 함께' 쓰는 것에 대한 일반 문구 (상대 약이 여기에 해당하는지는 약사와 확인하세요)")
        lines += [f"· {item} 설명서 [{sec}] {text}" for item, sec, text in general]
    lines.append("확인한 약")
    for r in dur_runs:
        for d in r.get("drugs", []):
            if d.get("product"):
                name = d["product"]
            elif d.get("ambiguous"):
                name = f"이름이 같은 제품 {len(d['ambiguous'])}개({', '.join(x.strip() for x in d['ambiguous'][:3])} 등) 모두"
            else:
                name = "제품을 찾지 못해 성분 이름으로"
            mats = ", ".join(d.get("materials") or d.get("ingredients") or []) or "성분 정보 없음"
            lines.append(f"· {d['input']}: {name} → 성분 {mats}")
        if r.get("not_resolved"):
            lines.append("· 확인하지 못한 이름: " + ", ".join(r["not_resolved"]))
    lines.append("목록에 없다는 것은 '같이 먹어도 안전하다'는 뜻이 아닙니다. 성분이 겹치거나 같은 효과의 약이 아닌지 의사·약사와 확인하세요.")
    return "\n".join(lines)


def score(q, rows, chosen):
    """평가 질문이면 정답과 비교 (scripts/eval_e2e.py와 같은 정의)"""
    text_of = {r["key"]: r["text"] for r in rows}
    core, ok = set(q["core_keys"]), set(q["core_keys"]) | set(q["rel_keys"])
    pred = {k for k in chosen if k.startswith("DUR:")} if q["category"] == "dur" else set(chosen)
    prohibit = {k for k in core if PROHIBIT.search(text_of.get(k, ""))}
    for r in rows:
        r["gold"] = "core" if r["key"] in core else "rel" if r["key"] in ok else None
    return {"qid": q["qid"], "variant": q["variant"], "type": q["type"], "split": q["split"],
            "item_name": q.get("item_name"), "category": q["category"],
            "core_n": len(core), "core_in_data": len(core & set(text_of)),
            "recall": round(len(pred & core) / len(core), 3) if core else None,
            "prohibit": round(len(pred & prohibit) / len(prohibit), 3) if prohibit else None,
            "precision": round(len(pred & ok) / len(pred), 3) if pred else None,
            "none_ok": (not pred) if not core else None}
