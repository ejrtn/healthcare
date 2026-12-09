"""학습 실험 한 번에 실행: 학습 전 평가 → LoRA 학습 → 학습 후 평가 → 결과 묶기

  !python .../kaggle/run_experiment.py router   도구 고르기 (라우터)
  !python .../kaggle/run_experiment.py answer   최종 답변 (학습 전 3B·7B + 학습 데이터 v1)
  !python .../kaggle/run_experiment.py answer2  최종 답변 학습 데이터 v2 (학습 + 학습 후 평가만)
  !python .../kaggle/run_experiment.py para     답변 데이터 v3 준비: 학습 질문 바꿔 쓰기 (Qwen 7B)
  !python .../kaggle/run_experiment.py answer3  최종 답변 학습 데이터 v3 (학습 + 학습 후 평가만)
  !python .../kaggle/run_experiment.py e2e_base 처음부터 끝까지 평가 기준점 (3B·라우터 어댑터, 답변 방식 A/B/C)
  !python .../kaggle/run_experiment.py select_D  번호 고르기(B) 학습: 약 데이터 D (select_G, select_DG, select_DGL도 같은 식)
  !python .../kaggle/run_experiment.py e2e_base2 e2e_base 다시: 3B 라우터·A 답변은 1차 결과를 쓰고 B/C(프롬프트 수정)·라우터 어댑터

각 단계는 별도 프로세스로 돌려서, 단계가 끝나면 GPU 메모리가 비워진다 (vLLM과 학습이 메모리를 나눠 쓰지 않음).
설정은 아래 EXPERIMENTS에 코드로 고정. 이미 결과 파일이 있는 단계는 건너뛴다 (끊겼다가 다시 돌릴 때).
결과: /kaggle/working/<실험>_results.zip  (이것 하나만 내려받으면 됨. 모델 폴더는 안 들어감)
"""
import glob
import os
import subprocess
import sys
import time
import zipfile

OUT = "/kaggle/working"
BASE = "Qwen/Qwen2.5-3B-Instruct"
# vLLM 평가 공통: 3B는 vLLM이 FlexAttention을 쓰는데 expandable_segments 메모리 설정과 충돌한다
# (RuntimeError: Expected curr_block->next == nullptr). 3B는 메모리가 넉넉하므로 끈다.
GEN = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}
GEN_RETRY = {"TP": "1", "CUDA_VISIBLE_DEVICES": "0"}  # 실패하면 GPU 1장으로 다시
TRAIN = {"BASE_MODEL": BASE, "CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
TRAIN_RETRY = {"BATCH": "1", "GRAD_ACC": "16"}  # 메모리 부족이면 1개씩 16번 누적 (실효 배치 같음)


def steps(exp):
    """(단계 이름, 스크립트, 환경변수, 끝나면 생기는 파일, 실패 시 다시 시도할 환경변수)"""
    merged = os.path.join(OUT, f"{exp}_merged")
    if exp == "router":
        task = {"TASKS": "agent", "AGENT_ANSWER": "0", **GEN}
        return [("1_base_3b", "answer_gen.py", {"MODEL": BASE, **task}, "agent_Qwen2.5-3B-Instruct_v4.jsonl", GEN_RETRY),
                ("2_train", "train_lora.py", {"RUN": "router", "DATA": "router_sft_v1", **TRAIN},
                 "router_merged/config.json", TRAIN_RETRY),
                ("3_tuned_3b", "answer_gen.py", {"MODEL": merged, **task}, "agent_router_merged_v4.jsonl", GEN_RETRY)]
    if exp == "answer":
        task = {"TASKS": "answer_eval", **GEN}
        return [("1_base_3b", "answer_gen.py", {"MODEL": BASE, **task}, "answer_eval_Qwen2.5-3B-Instruct_v4.jsonl",
                 GEN_RETRY),
                ("2_train", "train_lora.py", {"RUN": "answer", "DATA": "answer_sft_v1", **TRAIN},
                 "answer_merged/config.json", TRAIN_RETRY),
                ("3_tuned_3b", "answer_gen.py", {"MODEL": merged, **task}, "answer_eval_answer_merged_v4.jsonl",
                 GEN_RETRY),
                # 7B는 지금까지 기본 메모리 설정(expandable_segments:True)으로 문제없이 돌았으므로 그대로
                ("4_base_7b", "answer_gen.py", {"MODEL": "Qwen/Qwen2.5-7B-Instruct", "TASKS": "answer_eval"},
                 "answer_eval_Qwen2.5-7B-Instruct_v4.jsonl", None)]
    if exp == "answer2":
        # 답변 데이터 v2 (금지 문장 먼저·특정 약/질환 질문 등). 학습 전 3B·7B 결과는 answer 실험에서 이미 받았으므로 학습 + 학습 후 평가만
        task = {"TASKS": "answer_eval", "MAX_TOKENS": "1024", **GEN}
        return [("1_train", "train_lora.py", {"RUN": "answer2", "DATA": "answer_sft_v2", **TRAIN},
                 "answer2_merged/config.json", TRAIN_RETRY),
                ("2_tuned_3b", "answer_gen.py", {"MODEL": merged, **task}, "answer_eval_answer2_merged_v4.jsonl",
                 GEN_RETRY)]
    if exp == "para":
        # 답변 데이터 v3 준비: 학습 질문을 Qwen 7B로 바꿔 쓴다 (학습 없음, 20~30분)
        return [("1_para_7b", "paraphrase.py", {}, "para_v3.jsonl", None)]  # 7B는 GPU 1장에 안 들어감 → 다시 시도 없음
    if exp == "answer3":
        # 답변 데이터 v3 (요약 + 금지·상의·참고 묶음, 바꿔 쓴 질문, 술 질문 뺌). 학습 + 학습 후 평가만
        task = {"TASKS": "answer_eval", "MAX_TOKENS": "1024", **GEN}
        return [("1_train", "train_lora.py", {"RUN": "answer3", "DATA": "answer_sft_v3", **TRAIN},
                 "answer3_merged/config.json", TRAIN_RETRY),
                ("2_tuned_3b", "answer_gen.py", {"MODEL": merged, **task}, "answer_eval_answer3_merged_v4.jsonl",
                 GEN_RETRY)]
    if exp == "e2e_base":
        # 처음부터 끝까지 평가 기준점 (학습 전 3B + 라우터 어댑터). 라우터 → 도구 → 답변 A/B/C
        r3 = {"MODEL": BASE, **GEN}
        router = {"LORA": "models/router_lora_v1"}
        e = "e2e_gen.py"
        return [("1_route_3b", e, {"STAGE": "route", "TAG": "3b", **r3}, "e2e_route_3b.jsonl", GEN_RETRY),
                ("2_ans_3b_oracle", e, {"STAGE": "answer", "TAG": "3b", "SOURCE": "oracle", **r3},
                 "e2e_ans_3b_oracle.jsonl", GEN_RETRY),
                ("3_ans_3b_e2e", e, {"STAGE": "answer", "TAG": "3b", "SOURCE": "3b", **r3}, "e2e_ans_3b_3b.jsonl",
                 GEN_RETRY),
                ("4_route_3b_router", e, {"STAGE": "route", "TAG": "3brouter", **r3, **router},
                 "e2e_route_3brouter.jsonl", GEN_RETRY),
                ("5_ans_3b_on_router", e, {"STAGE": "answer", "TAG": "3b", "SOURCE": "3brouter", **r3},
                 "e2e_ans_3b_3brouter.jsonl", GEN_RETRY)]
    if exp == "e2e_base2":
        # 1차 e2e_base: B/C 프롬프트의 예시 번호(S3, S7)를 모델이 그대로 따라 썼고, 라우터 어댑터 단계는 메모리 부족.
        # 3B 라우터 결과(SEED)와 3B A 답변(PREV)은 1차 결과를 쓰고, 나머지를 돈다
        r3 = {"MODEL": BASE, **GEN}
        bc = {"MODES": "B,C"}
        prev = "data/kaggle/e2e_run1/e2e_ans_3b_{}.jsonl"
        e = "e2e_gen.py"
        return [("2_ans_3b_oracle", e, {"STAGE": "answer", "TAG": "3b", "SOURCE": "oracle", "PREV": prev.format("oracle"),
                                         **bc, **r3}, "e2e_ans_3b_oracle.jsonl", GEN_RETRY),
                ("3_ans_3b_e2e", e, {"STAGE": "answer", "TAG": "3b", "SOURCE": "3b", "PREV": prev.format("3b"), **bc, **r3},
                 "e2e_ans_3b_3b.jsonl", GEN_RETRY),
                ("4_route_3b_router", e, {"STAGE": "route", "TAG": "3brouter", "LORA": "models/router_lora_v1", **r3},
                 "e2e_route_3brouter.jsonl", GEN_RETRY),
                ("5_ans_3b_on_router", e, {"STAGE": "answer", "TAG": "3b", "SOURCE": "3brouter", **r3},
                 "e2e_ans_3b_3brouter.jsonl", GEN_RETRY)]
    if exp in ("select_D", "select_G", "select_DG", "select_DGL"):
        # 번호 고르기(B) 학습: D(약) / G(약이 아닌 규칙 문서) / DG(반반). 합치지 않고 어댑터를 vLLM에 얹어 평가 (GPU 1장:
        # e2e_base2에서 어댑터 + GPU 2장은 메모리 부족, 1장은 끝까지 돌았음). 답변 모델만 바뀌고, 도구 결과는
        # 정답 도구 결과(oracle)와 라우터 어댑터 결과(3brouter, 묶음의 e2e_run2에서 복사)
        name = exp.split("_")[1]
        run = f"sel{name}"
        ev = {"STAGE": "answer", "MODES": "B", "TAG": run, "MODEL": BASE, "LORA": os.path.join(OUT, f"{run}_lora"),
              "TP": "1", "CUDA_VISIBLE_DEVICES": "0", **GEN}
        retry = {"GPU_UTIL": "0.50"}
        return [("1_train", "train_lora.py", {"RUN": run, "DATA": f"select_{name}", "MERGE": "0", **TRAIN},
                 f"{run}_lora/adapter_config.json", TRAIN_RETRY),
                ("2_eval_oracle", "e2e_gen.py", {**ev, "SOURCE": "oracle"}, f"e2e_ans_{run}_oracle.jsonl", retry),
                ("3_eval_router", "e2e_gen.py", {**ev, "SOURCE": "3brouter"}, f"e2e_ans_{run}_3brouter.jsonl", retry)]
    raise SystemExit(f"실험 이름은 router, answer, answer2, para, answer3, e2e_base, e2e_base2, select_D, select_G, "
                     f"select_DG, select_DGL: {exp}")


def find_bundle():
    hits = glob.glob("/kaggle/input/**/drug-agent/kaggle/train_lora.py", recursive=True)
    assert hits, ("입력 데이터셋에서 drug-agent/kaggle/train_lora.py를 찾지 못했습니다. "
                  "새 drug_agent_bundle.zip으로 데이터셋을 바꿨는지 확인하세요")
    return os.path.dirname(os.path.dirname(hits[0]))


def run(exp, name, script, env_extra, expect, retry_env=None):
    """script를 별도 프로세스로 실행하고, 끝나면 expect 파일이 생겼는지 확인한다. 실패하면 retry_env로 한 번 더."""
    if os.path.exists(expect):
        print(f"===== {name} 건너뜀: 이미 있음 ({expect}) =====", flush=True)
        return
    tries = [env_extra] + ([{**env_extra, **retry_env}] if retry_env else [])
    for k, extra in enumerate(tries):
        log = os.path.join(OUT, f"log_{exp}_{name}{'_retry' if k else ''}.txt")
        print(f"\n===== {name} 시작{' (다시 시도)' if k else ''}: {extra} =====", flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.Popen([sys.executable, script], env={**os.environ, **extra}, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                f.write(line)
                if "%|" not in line:  # 진행 막대 줄은 화면에 덜 찍기 (로그 파일에는 다 남김)
                    print(line, end="", flush=True)
            p.wait()
        print(f"===== {name} 끝: 종료 코드 {p.returncode}, {(time.time() - t0) / 60:.1f}분 =====", flush=True)
        if p.returncode == 0 and os.path.exists(expect):
            return
    raise SystemExit(f"[{name}] 실패. {log} 마지막 부분을 붙여 주세요. (기대한 파일: {expect})")


def main():
    exp = sys.argv[1] if len(sys.argv) > 1 else "router"
    root = find_bundle()
    print("묶음 위치:", root, "/ 실험:", exp)
    outputs = []
    if exp == "e2e_base2":  # 1차 실행의 3B 라우터 결과를 그대로 쓴다 (3_ans_3b_e2e가 읽음)
        import shutil
        for f in ("e2e_route_3b.jsonl", "e2e_meta_route_3b_route.json"):
            src = os.path.join(root, "data", "kaggle", "e2e_run1", f)
            if os.path.exists(src) and not os.path.exists(os.path.join(OUT, f)):
                shutil.copy(src, OUT)
        outputs.append(os.path.join(OUT, "e2e_route_3b.jsonl"))
    if exp.startswith("select_"):  # 라우터 어댑터의 도구 결과 (3_eval_router가 읽음)
        import shutil
        src = os.path.join(root, "data", "kaggle", "e2e_run2", "e2e_route_3brouter.jsonl")
        if not os.path.exists(os.path.join(OUT, "e2e_route_3brouter.jsonl")):
            shutil.copy(src, OUT)
    for name, script, env, expect, retry in steps(exp):
        run(exp, name, os.path.join(root, "kaggle", script), env, os.path.join(OUT, expect), retry)
        outputs.append(os.path.join(OUT, expect))

    zpath = os.path.join(OUT, f"{exp}_results.zip")
    files = [p for p in outputs if p.endswith(".jsonl")] + [os.path.join(OUT, f"train_stats_{exp}.json")]
    files += glob.glob(os.path.join(OUT, "run_meta_*.json")) + glob.glob(os.path.join(OUT, f"log_{exp}_*.txt"))
    files += glob.glob(os.path.join(OUT, "e2e_meta_*.json")) if exp.startswith(("e2e", "select")) else []
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            if os.path.exists(p):
                z.write(p, os.path.basename(p))
    print(f"\n완료 → {zpath} 를 내려받으세요")


if __name__ == "__main__":
    main()
