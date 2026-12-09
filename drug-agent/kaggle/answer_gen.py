"""Kaggle 노트북에서 실행 (vLLM, T4 x2). 입력: drug_agent_bundle.zip을 올린 데이터셋 하나.

노트북 설정: Accelerator = GPU T4 x2, Internet = On, 입력 데이터셋 추가.
첫 셀:  !pip install -q "vllm==0.10.2" "transformers==4.56.2"
        (최신 vllm은 T4에서 cutlass 오류, transformers 5.x는 vllm 0.10.2와 충돌 → 둘 다 고정. 설치 후 Restart)
둘째 셀: !python <묶음>/kaggle/answer_gen.py  (붙여 넣기 대신. 모델은 환경변수 MODEL)

하는 일
  1) answers: prompts.jsonl (검색 고정 + 답변 프롬프트) → 답변
  2) agent:   router_v1.jsonl 질문마다 Agent 루프 (도구를 하나씩 반복 호출, 최대 4번) → 모은 결과로 답변
결과 (/kaggle/working)
  answers_<모델>_<프롬프트 버전>.jsonl, agent_<모델>_<프롬프트 버전>.jsonl, run_meta_<모델>.json

모델을 바꾸려면 아래 MODEL만 바꾼다.
"""
import glob
import json
import os
import sys
import time

# 어텐션 백엔드는 vllm이 GPU를 보고 고르게 둔다 (0.10.2는 'TRITON_ATTN' 이름을 모름 → 지정하면 오류)
os.environ.pop("VLLM_ATTENTION_BACKEND", None)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # 메모리 조각화 완화 (torch import 전에)

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct")  # 학습한 모델이면 폴더 경로 (예: /kaggle/working/router_merged)
TASKS = os.environ.get("TASKS", "answers,agent").split(",")  # Agent만: TASKS=agent
AGENT_ANSWER = os.environ.get("AGENT_ANSWER", "1") == "1"  # 0이면 Agent 최종 답변 생략 (도구 고르기만 비교할 때)
OUT_DIR = "/kaggle/working"


def find_bundle():
    """입력 데이터셋에서 drug-agent 폴더(압축이 풀린 것) 찾기"""
    hits = glob.glob("/kaggle/input/**/drug-agent/src/agent.py", recursive=True)
    assert hits, "입력 데이터셋에서 drug-agent/src/agent.py를 찾지 못했습니다 (drug_agent_bundle.zip을 올렸는지 확인)"
    return os.path.dirname(os.path.dirname(hits[0]))


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    root = find_bundle()
    sys.path.insert(0, os.path.join(root, "src"))
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from agent import TOOLS, Agent
    from corpus import load_chunks
    from dur import Dur
    from rag import PROMPT_VERSION

    t0 = time.time()
    tp = int(os.environ.get("TP", torch.cuda.device_count()))  # GPU 몇 장에 나눌지 (기본: 전부)
    llm = LLM(model=MODEL, dtype="half", tensor_parallel_size=tp,
              max_model_len=8192, gpu_memory_utilization=0.80, disable_custom_all_reduce=True, seed=0,
              max_num_seqs=32,  # 한 번에 처리하는 요청 수 제한 (T4 16GB에서 메모리 부족 방지)
              enforce_eager=True)  # T4: 컴파일·CUDA graph 단계 생략 (구형 GPU에서 실패가 잦음)
    short = MODEL.rstrip("/").split("/")[-1]
    tag = f"{short}_{PROMPT_VERSION}"
    meta = {"model": MODEL, "prompt_ver": PROMPT_VERSION, "vllm": vllm.__version__, "torch": torch.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "load_sec": round(time.time() - t0, 1), "temperature": 0.0, "tasks": {}}
    answer_params = SamplingParams(temperature=0.0, max_tokens=512)

    # 1) 고정 검색 + 답변 (기존 답변 평가와 같은 방식)
    if "answers" in TASKS:
        run_answers(llm, root, tag, answer_params, meta)
    if "agent" in TASKS:
        run_agent(llm, root, tag, answer_params, meta, TOOLS, Agent, load_chunks, Dur)
    if "answer_eval" in TASKS:
        run_answer_eval(llm, root, tag, answer_params, meta)

    with open(os.path.join(OUT_DIR, f"run_meta_{short}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


def run_answers(llm, root, tag, answer_params, meta):
    with open(os.path.join(root, "data", "kaggle", "answer_input", "prompts.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    t0 = time.time()
    outs = llm.chat([r["messages"] for r in rows], answer_params, use_tqdm=True)
    write_jsonl(os.path.join(OUT_DIR, f"answers_{tag}.jsonl"), [
        {"qid": r["qid"], "answer": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
         "n_prompt_tokens": len(o.prompt_token_ids), "n_tokens": len(o.outputs[0].token_ids)} for r, o in zip(rows, outs)])
    meta["tasks"]["answers"] = {"n": len(rows), "sec": round(time.time() - t0, 1)}


def run_answer_eval(llm, root, tag, answer_params, meta):
    """답변 모델 평가: answer_v1.jsonl (도구 결과 고정 + 질문) → 답변"""
    with open(os.path.join(root, "data", "eval", "answer_v1.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    t0 = time.time()
    # 원문을 길게 옮기는 학습 모델은 512토큰에서 잘릴 수 있다 → MAX_TOKENS로 늘림 (기본 512 = 이전 실행과 같음)
    from vllm import SamplingParams
    params = SamplingParams(temperature=0.0, max_tokens=int(os.environ.get("MAX_TOKENS", 512)))
    meta["answer_eval_max_tokens"] = params.max_tokens
    outs = llm.chat([r["messages"] for r in rows], params, use_tqdm=True)
    write_jsonl(os.path.join(OUT_DIR, f"answer_eval_{tag}.jsonl"), [
        {"qid": r["qid"], "answer": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
         "n_prompt_tokens": len(o.prompt_token_ids), "n_tokens": len(o.outputs[0].token_ids)} for r, o in zip(rows, outs)])
    meta["tasks"]["answer_eval"] = {"n": len(rows), "sec": round(time.time() - t0, 1)}


def run_agent(llm, root, tag, answer_params, meta, TOOLS, Agent, load_chunks, Dur):
    """Agent 루프: 도구를 하나씩 반복 호출 → 답변"""
    from vllm import SamplingParams
    with open(os.path.join(root, "data", "eval", "router_v1.jsonl"), encoding="utf-8") as f:
        qs = [json.loads(line) for line in f]
    agent = Agent(load_chunks(os.path.join(root, "data", "processed", "chunks.jsonl")), Dur())
    loop_params = SamplingParams(temperature=0.0, max_tokens=256)
    n_calls = [0]

    def chat_fn(conversations):
        n_calls[0] += 1
        return [o.outputs[0].text for o in llm.chat(conversations, loop_params, use_tqdm=True, tools=TOOLS)]

    t0 = time.time()
    states = agent.run([q["question"] for q in qs], chat_fn)
    loop_sec = time.time() - t0
    t0 = time.time()
    if AGENT_ANSWER:
        finals = [(o.outputs[0].text, o.outputs[0].finish_reason) for o in
                  llm.chat([Agent.answer_messages(s["question"], s["results"]) for s in states], answer_params, use_tqdm=True)]
    else:
        finals = [("", "skipped")] * len(states)
    write_jsonl(os.path.join(OUT_DIR, f"agent_{tag}.jsonl"), [
        {"qid": q["qid"], "steps": s["steps"], "stop": s["stop"],
         "tool_results": [{k: v for k, v in r.items() if k != "leaflet"} | ({"product": r["leaflet"]["item_name"] if r.get("leaflet") else None}
                           if r["tool"] == "search_leaflet" else {}) for r in s["results"]],
         "answer": text, "finish_reason": reason}
        for q, s, (text, reason) in zip(qs, states, finals)])
    meta["tasks"]["agent"] = {"n": len(qs), "loop_rounds": n_calls[0], "loop_sec": round(loop_sec, 1),
                              "answer_sec": round(time.time() - t0, 1)}


if __name__ == "__main__":
    main()
