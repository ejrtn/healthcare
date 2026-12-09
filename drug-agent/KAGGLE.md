# Kaggle에서 답변 생성하기

로컬에서 검색·프롬프트까지 만들고, Kaggle GPU에서는 생성만 한다.

## 1. 로컬: 입력 묶음 만들기
```
cd drug-agent
.venv\Scripts\python.exe scripts\export_prompts.py
.venv\Scripts\python.exe scripts\pack_kaggle.py
```
→ `data/kaggle/drug_agent_bundle.zip` (코드 + 설명서·DUR 데이터 + 평가 질문, 약 8MB, API 키 없음)

Agent 루프는 모델 호출 사이에 도구(설명서 검색, DUR)를 실행해야 해서 코드와 데이터를 함께 올린다.

## 2. Kaggle: 데이터셋 올리기
1. kaggle.com → Datasets → **New Dataset** (또는 기존 `drug-agent-answer-input`에서 **New Version**)
2. `drug_agent_bundle.zip` 하나를 끌어다 놓기 (Kaggle이 압축을 풀어 줌)
3. Private → Create

## 3. Kaggle: 노트북 실행
1. Settings: **Accelerator = GPU T4 x2**, **Internet = On**, **Add Input** → 위 데이터셋
2. 첫 셀:
   ```
   !pip install -q "vllm==0.10.2" "transformers==4.56.2"
   ```
   설치 후 **Run → Restart & clear cell outputs** 한 번
3. 둘째 셀 (코드를 붙여 넣지 말고 이 한 줄):
   ```
   import glob; S = glob.glob('/kaggle/input/**/drug-agent/kaggle/answer_gen.py', recursive=True)[0]; print(S)
   !python {S}
   ```
   모델·작업은 환경변수로 바꾼다 (기본: 7B, 답변 + Agent). 예: 셀 앞에 `import os; os.environ["MODEL"]="Qwen/Qwen2.5-3B-Instruct"`
   - 하는 일: ① 고정 검색 답변 230개 ② Agent 루프 330개 (도구를 하나씩 최대 4번) + 최종 답변
4. Output(`/kaggle/working`)에서 내려받기:
   - `answers_<모델>_<프롬프트버전>.jsonl` (고정 검색 답변)
   - `agent_<모델>_<프롬프트버전>.jsonl` (Agent: 단계별 도구 호출 + 최종 답변)
   - `run_meta_<모델>.json` (실행 기록)

## 4. 로컬: 결과 넣기
내려받은 파일을 `drug-agent/data/kaggle/answer_output/` 에 넣고 알려주면 채점한다
(`scripts/eval_answers.py` 답변, `scripts/eval_agent.py` Agent).

## 오류가 나면
- 오류 메시지 마지막 30줄 정도를 그대로 붙여 주면 된다. "See root cause above"면 그 위의 `ERROR`/`EngineCore` 줄이 진짜 원인.
- 겪은 오류: `Worker failed with error 'No module named 'cutlass''` → `nvidia-cutlass-dsl` 추가 설치 + `enforce_eager=True`, 설치 후 Run → Restart 하고 다시 실행.
- 겪은 오류: `Qwen2Tokenizer has no attribute all_special_tokens_extended` → Kaggle 기본 transformers(5.x)가 vllm 0.10.2보다 새로워서 생김. `!pip install -q "vllm==0.10.2" "transformers==4.56.2"`로 함께 고정하고 Restart.
- 겪은 오류: `Invalid attention backend: 'TRITON_ATTN'` → 0.10.2에는 없는 이름. 스크립트에서 백엔드 지정을 빼고 vllm이 고르게 함.
- T4는 bf16 미지원 → 스크립트에서 `dtype="half"`로 지정.
- 겪은 오류: 생성 중 `CUDA out of memory` (v2 실행) → `gpu_memory_utilization` 0.90→0.80, `max_num_seqs=32`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## 학습 실험 (LoRA) + 학습 전후 비교 — 라우터 / 답변
데이터셋을 **새 `drug_agent_bundle.zip`**으로 바꾼다 (New Version). **새 노트북**, GPU T4 x2, Internet On, Add Input → 데이터셋.
코드를 셀에 붙여 넣지 않는다 (붙여 넣으면 셀에서 준 설정이 빠지고, vLLM이 GPU를 잡은 채 남아 학습이 메모리 부족이 된다).

셀 1 (설치가 끝나면 Run → Restart):
```
!pip install -q "vllm==0.10.2" "transformers==4.56.2" "peft==0.17.1"
```
셀 2 (실험 이름만 바꾼다: `router`, `answer`, `answer2`, `para`, `answer3`):
```
import glob; S = glob.glob('/kaggle/input/**/drug-agent/kaggle/run_experiment.py', recursive=True)[0]; print(S)
!python {S} answer
```
`kaggle/run_experiment.py`가 단계별로 따로 실행한다 (단계가 끝나면 GPU 메모리가 비워짐, 설정은 코드에 고정, 끝난 단계는 건너뜀):

| 실험 | 단계 | 결과 파일 |
|---|---|---|
| router (약 2시간) | 1 학습 전 3B 도구 고르기 → 2 LoRA 학습 → 3 학습 후 3B | `agent_*_v4.jsonl`, `train_stats_router.json` |
| answer (약 2.5~3시간) | 1 학습 전 3B 답변 → 2 LoRA 학습 → 3 학습 후 3B → 4 7B 답변(비교용) | `answer_eval_*_v4.jsonl`, `train_stats_answer.json` |
| answer2 (약 4~4.5시간) | 1 LoRA 학습 (답변 데이터 v2, 2,512개) → 2 학습 후 3B 답변 (최대 1,024토큰) | `answer_eval_answer2_merged_v4.jsonl`, `train_stats_answer2.json` |
| para (약 20~30분) | 학습 질문 2,610개를 Qwen 7B로 바꿔 쓰기 (질문마다 3개). 받은 `para_v3.jsonl`을 `data/train/answer_para_v3/`에 두고 `build_answer_sft.py`를 다시 실행 | `para_v3.jsonl` |
| answer3 (약 4~4.5시간) | 1 LoRA 학습 (답변 데이터 v3) → 2 학습 후 3B 답변 (최대 1,024토큰) | `answer_eval_answer3_merged_v4.jsonl`, `train_stats_answer3.json` |
| e2e_base (약 1.5~2시간) | 처음부터 끝까지 평가 기준점 (`kaggle/e2e_gen.py`, 질문 530개). 3B: 라우터 → 답변 A/B/C (정답 도구 결과 / 자기 라우터 결과) → 라우터 어댑터(vLLM LoRA)로 라우터만 → 그 결과로 3B 답변 | `e2e_route_*.jsonl`, `e2e_ans_*.jsonl`, `e2e_meta_*.json` → `scripts/eval_e2e.py`로 채점 |
| select_D / select_G / select_DG / select_DGL (실제 학습+평가 D 약 3.3시간, G 약 1.7시간, DG 약 2.6시간, DGL 약 2.4시간 학습) | 번호 고르기(B) 학습: 1 LoRA 학습 (`select_*` 1,500개, 합치지 않음) → 2 어댑터를 vLLM에 얹어 B 평가 (정답 도구 결과) → 3 B 평가 (라우터 어댑터 결과) | `e2e_ans_sel*_*.jsonl`, `train_stats_sel*.json` |
| e2e_base2 (약 1~1.5시간) | e2e_base 다시 실행. 3B 라우터 결과와 A 답변은 1차 결과(`data/kaggle/e2e_run1/`, 묶음에 포함)를 쓰고, B/C(프롬프트 수정) → 라우터 어댑터를 돈다 | 위와 같음 |

단계가 실패하면 멈추고 `log_<실험>_<단계>.txt`를 알려 준다 → 그 파일 마지막 부분을 붙여 주면 된다.
내려받을 파일: **`/kaggle/working/<실험>_results.zip` 하나** → 풀어서 `data/kaggle/answer_output/`에 넣기.
(`*_merged/`, `*_lora_ckpt/` 모델 폴더는 받지 않아도 됨. 어댑터 `*_lora/`는 보관용으로 선택)

오류 기록 (라우터 실험)
- 1단계(학습 전 3B)에서 `RuntimeError: Expected curr_block->next == nullptr` (`flex_attention.py` → `cudagraph_trees`) → 3B는 vLLM이 FlexAttention을 고르는데, 7B 메모리 부족 때문에 넣은 `expandable_segments:True`와 충돌하는 것으로 보임 (확인된 원인은 아님). `run_experiment.py`가 3B 평가에서는 이 설정을 끄고, 그래도 실패하면 GPU 1장(`TP=1`)으로 한 번 더 시도한다. 이미 끝난 단계는 건너뛴다.
- 2단계(학습) 27분쯤 `torch.OutOfMemoryError ... Tried to allocate 2.08 GiB` → 배치 4×누적 4에서 2×8로 (실효 배치 16 그대로), 학습에는 `expandable_segments:True`. 그래도 부족하면 자동으로 1×16으로 다시 시도.
- e2e_base 4단계(라우터 어댑터를 vLLM에 얹은 3B)에서 `torch.OutOfMemoryError ... Tried to allocate 1.30 GiB` (FlexAttention 마스크) → LoRA를 쓰는 실행만 `gpu_memory_utilization` 0.80→0.60 (`e2e_gen.py`의 `GPU_UTIL`).
- 학습 코드: 어휘 15만 개 × 모든 위치 출력이 메모리를 많이 써서, 정답 위치에서만 출력을 계산하도록 바꿈 (`train_lora.py` label_only_loss). 답변 데이터는 입력이 길어(최대 약 2,500토큰) 필요.
