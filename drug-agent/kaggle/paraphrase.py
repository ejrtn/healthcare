"""학습 질문 바꿔 쓰기 (Kaggle, vLLM, Qwen2.5-7B-Instruct, T4 x2)

입력: <묶음>/data/train/answer_para_v3/input.jsonl  ({"q0": 틀 질문, "messages": 바꿔 쓰기 요청})
출력: /kaggle/working/para_v3.jsonl  ({"q0": …, "cands": [바꿔 쓴 질문 3개]})
정답은 바꾸지 않는다. 바꿔 쓴 질문은 내 컴퓨터에서 build_answer_sft.py가 검사(제품명·숫자·주제 유지 등)한 뒤에만 쓴다.
보통 run_experiment.py para 로 실행.
"""
import glob
import json
import os
import time

os.environ.pop("VLLM_ATTENTION_BACKEND", None)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct")
OUT = "/kaggle/working/para_v3.jsonl"


def main():
    hits = glob.glob("/kaggle/input/**/drug-agent/data/train/answer_para_v3/input.jsonl", recursive=True)
    assert hits, "입력 데이터셋에서 answer_para_v3/input.jsonl을 찾지 못했습니다 (새 묶음을 올렸는지 확인)"
    rows = [json.loads(line) for line in open(hits[0], encoding="utf-8")]
    import torch
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=MODEL, dtype="half", tensor_parallel_size=int(os.environ.get("TP", torch.cuda.device_count())),
              max_model_len=2048, gpu_memory_utilization=0.85, disable_custom_all_reduce=True, seed=0,
              max_num_seqs=64, enforce_eager=True)
    params = SamplingParams(n=3, temperature=0.9, top_p=0.95, max_tokens=96, seed=0)
    outs = llm.chat([r["messages"] for r in rows], params, use_tqdm=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({"q0": r["q0"], "cands": [c.text.strip() for c in o.outputs]}, ensure_ascii=False) + "\n")
    print(f"{len(rows)}개 → {OUT} ({(time.time() - t0) / 60:.1f}분)")


if __name__ == "__main__":
    main()
