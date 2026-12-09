"""처음부터 끝까지(e2e) 평가 실행 (Kaggle, vLLM). 보통 run_experiment.py e2e_base 로 실행.

STAGE=route   라우터: e2e_v1.jsonl 질문마다 Agent 루프(도구 고르기 → 실행) → e2e_route_<TAG>.jsonl
STAGE=answer  같은 도구 결과로 세 방식을 모두 돌린다 → e2e_ans_<TAG>_<SOURCE>.jsonl
  A  생성형: 도구 결과 JSON + 질문 → 답 문장 (지금 서비스 방식)
  B  고르기: 문장마다 번호를 붙여 보여 주고 필요한 번호만 고름 (1번 호출)
  C  넓게 고르기 → 고른 문장만 다시 보여 주고 추리기(rerank) (2번 호출)
  SOURCE=oracle  정답 도구 결과 (answer_v1.jsonl의 데이터; 간접형은 같은 약의 데이터) → 답변 단계만 잼
  SOURCE=<태그>  e2e_route_<태그>.jsonl의 실제 도구 결과 → 처음부터 끝까지
환경변수: MODEL, LORA(어댑터 폴더, 묶음 기준 상대 경로 가능), TAG, SOURCE, MODES(기본 A,B,C), TP
  PREV  이전 실행의 e2e_ans 파일(묶음 기준 상대 경로). MODES에 없는 방식(예: A)은 다시 돌리지 않고 거기서 가져온다
  GPU_UTIL  vLLM 메모리 비율 (기본 0.80, LoRA는 0.60: 3B의 FlexAttention이 KV 캐시 크기에 비례하는 마스크를 따로 잡아
            LoRA까지 얹으면 메모리 부족이 났음)
방식별 걸린 시간·토큰 수는 e2e_meta_<STAGE>_<TAG>_<SOURCE>.json
"""
import glob
import json
import os
import sys
import time

os.environ.pop("VLLM_ATTENTION_BACKEND", None)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

STAGE = os.environ.get("STAGE", "route")
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-3B-Instruct")
LORA = os.environ.get("LORA", "")
TAG = os.environ.get("TAG", "model")
SOURCE = os.environ.get("SOURCE", "oracle")
MODES = os.environ.get("MODES", "A,B,C").split(",")
OUT_DIR = "/kaggle/working"


def find_bundle():
    hits = glob.glob("/kaggle/input/**/drug-agent/src/agent.py", recursive=True)
    assert hits, "입력 데이터셋에서 drug-agent/src/agent.py를 찾지 못했습니다"
    return os.path.dirname(os.path.dirname(hits[0]))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    root = find_bundle()
    sys.path.insert(0, os.path.join(root, "src"))
    import torch
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from agent import TOOLS, Agent
    from corpus import load_chunks
    from dur import Dur
    from keys import RERANK_PROMPT, SELECT_PROMPT, WIDE_PROMPT, keyed_messages, parse_selection, units

    qs = read_jsonl(os.path.join(root, "data", "eval", "e2e_v1.jsonl"))
    lora_path = LORA if (not LORA or os.path.isabs(LORA)) else os.path.join(root, LORA)
    t0 = time.time()
    llm = LLM(model=MODEL, dtype="half", tensor_parallel_size=int(os.environ.get("TP", torch.cuda.device_count())),
              max_model_len=8192, gpu_memory_utilization=float(os.environ.get("GPU_UTIL", 0.60 if LORA else 0.80)), disable_custom_all_reduce=True, seed=0,
              max_num_seqs=32, enforce_eager=True, enable_lora=bool(LORA), max_lora_rank=16)
    lora = LoRARequest("adapter", 1, lora_path) if LORA else None
    meta = {"stage": STAGE, "model": MODEL, "lora": LORA, "tag": TAG, "source": SOURCE, "n": len(qs),
            "load_sec": round(time.time() - t0, 1), "modes": {}}

    def chat(convs, params, **kw):
        """→ (출력 목록, 걸린 초, 입력 토큰 합, 출력 토큰 목록)"""
        if not convs:
            return [], 0.0, 0, []
        t = time.time()
        outs = llm.chat(convs, params, use_tqdm=True, lora_request=lora, **kw)
        return ([o.outputs[0] for o in outs], time.time() - t, sum(len(o.prompt_token_ids) for o in outs),
                [len(o.outputs[0].token_ids) for o in outs])

    if STAGE == "route":
        agent = Agent(load_chunks(os.path.join(root, "data", "processed", "chunks.jsonl")), Dur())
        params = SamplingParams(temperature=0.0, max_tokens=256)
        stat = {"sec": 0.0, "in_tok": 0, "out_tok": 0, "rounds": 0}

        def chat_fn(convs):
            outs, sec, tin, tout = chat(convs, params, tools=TOOLS)
            stat["sec"] += sec
            stat["in_tok"] += tin
            stat["out_tok"] += sum(tout)
            stat["rounds"] += 1
            return [o.text for o in outs]

        states = agent.run([q["question"] for q in qs], chat_fn)
        write_jsonl(os.path.join(OUT_DIR, f"e2e_route_{TAG}.jsonl"), [
            {"qid": q["qid"], "steps": s["steps"], "stop": s["stop"],
             "results": [{k: v for k, v in r.items() if k != "match"} for r in s["results"]]}
            for q, s in zip(qs, states)])
        meta["modes"]["route"] = {k: round(v, 1) if isinstance(v, float) else v for k, v in stat.items()}
    else:
        if SOURCE == "oracle":
            ev = {e["qid"]: e for e in read_jsonl(os.path.join(root, "data", "eval", "answer_v1.jsonl"))}

            def data_of(e):
                d = e["messages"][1]["content"]
                return json.loads(d.split("[데이터]\n", 1)[1].rsplit("\n\n[질문]", 1)[0]) if "[데이터]\n[" in d else []

            results = {q["qid"]: data_of(ev[q["qid"].rstrip("i")]) for q in qs}
        else:
            results = {r["qid"]: r["results"] for r in read_jsonl(os.path.join(OUT_DIR, f"e2e_route_{SOURCE}.jsonl"))}
        rows = []
        for q in qs:
            us = units(results[q["qid"]])
            rows.append({"qid": q["qid"], "units": [[u["key"], u["text"]] for u in us], "_us": us,
                         "_res": results[q["qid"]], "_q": q["question"]})

        prev = os.environ.get("PREV", "")
        if prev:  # 이전 실행에서 이번에 안 돌리는 방식을 가져온다 (도구 결과가 같아야 하므로 units가 같은지 확인)
            old = {r["qid"]: r for r in read_jsonl(os.path.join(root, prev))}
            for r in rows:
                o = old[r["qid"]]
                assert o["units"] == r["units"], f"PREV의 도구 결과가 다릅니다: {r['qid']}"
                for k in ("A", "B", "C1", "C"):
                    if k in o and k[0] not in MODES:
                        r[k] = o[k]
            meta["prev"] = prev
        if "A" in MODES:
            params = SamplingParams(temperature=0.0, max_tokens=int(os.environ.get("MAX_TOKENS", 1024)))
            outs, sec, tin, tout = chat([Agent.answer_messages(r["_q"], r["_res"]) for r in rows], params)
            for r, o, n in zip(rows, outs, tout):
                r["A"] = {"text": o.text, "finish": o.finish_reason, "out_tok": n}
            meta["modes"]["A"] = {"sec": round(sec, 1), "calls": len(rows), "in_tok": tin, "out_tok": sum(tout)}

        sel = SamplingParams(temperature=0.0, max_tokens=160)

        def select(prompt, todo, field, idx_of=None):
            """todo 행마다 번호 고르기 1번. 문장이 없는 행은 모델을 부르지 않고 빈 선택."""
            convs, shown = [], []
            for r in todo:
                m, s, cut = keyed_messages(r["_q"], r["_us"], prompt, idx_of(r) if idx_of else None)
                convs.append(m)
                shown.append((s, cut))
            outs, sec, tin, tout = chat(convs, sel)
            for r, o, (s, cut), n in zip(todo, outs, shown, tout):
                idx, bad = parse_selection(o.text, s)
                r[field] = {"text": o.text, "idx": idx, "keys": [r["_us"][i]["key"] for i in idx], "invalid": bad,
                            "cut": cut, "out_tok": n}
            return {"sec": round(sec, 1), "calls": len(todo), "in_tok": tin, "out_tok": sum(tout)}

        empty = {"text": "", "idx": [], "keys": [], "invalid": 0, "cut": False, "out_tok": 0}
        with_units = [r for r in rows if r["_us"]]
        if "B" in MODES:
            meta["modes"]["B"] = select(SELECT_PROMPT, with_units, "B")
            for r in rows:
                r.setdefault("B", empty)
        if "C" in MODES:
            m1 = select(WIDE_PROMPT, with_units, "C1")
            second = [r for r in with_units if r["C1"]["idx"]]
            m2 = select(RERANK_PROMPT, second, "C", idx_of=lambda r: r["C1"]["idx"])
            for r in rows:
                r.setdefault("C1", empty)
                r.setdefault("C", empty)
            meta["modes"]["C"] = {"pass1": m1, "pass2": m2, "sec": round(m1["sec"] + m2["sec"], 1)}
        write_jsonl(os.path.join(OUT_DIR, f"e2e_ans_{TAG}_{SOURCE}.jsonl"),
                    [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])

    with open(os.path.join(OUT_DIR, f"e2e_meta_{STAGE}_{TAG}_{SOURCE if STAGE == 'answer' else 'route'}.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
