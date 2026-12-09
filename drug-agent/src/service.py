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
from agent import TOOLS, Agent, compact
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
    def ask(self, question, router_lora=True, select_lora=True, age_rule=True, gold=None):
        if self.status["state"] != "ready":
            raise RuntimeError("모델을 아직 불러오는 중입니다")
        with self.lock:  # CPU 하나라 한 번에 한 질문
            return self._ask(question, router_lora, select_lora, age_rule, gold)

    def _ask(self, question, router_lora, select_lora, age_rule, gold):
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

        st = self.agent.run([question], chat_fn)[0]
        results = st["results"]
        us = units(results)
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
        if not results:
            message = NO_TOOL if st["stop"] == "done" else "도구를 부르지 못했습니다 (라우터 출력 형식 오류)."
        elif dur_runs and not any(u["key"].startswith("DUR:") for u in us):
            message = no_contra_message(dur_runs, self.leaflet_mentions(dur_runs))
        elif not us:
            message = "질문한 약의 설명서나 병용금기 정보를 찾지 못했습니다."
        elif not chosen:
            message = "설명서에서 질문에 해당하는 문장을 찾지 못했습니다."
        else:
            message = None

        out = {"question": question,
               "settings": {"router_lora": router_lora, "select_lora": select_lora, "age_rule": age_rule},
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
