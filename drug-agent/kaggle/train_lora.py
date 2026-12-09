"""LoRA 학습 (Kaggle T4, fp16) → 어댑터 저장 → 기본 모델에 합쳐 저장. 라우터·답변 공용.

  RUN=router DATA=router_sft_v1 python train_lora.py   → router_lora/, router_merged/, train_stats_router.json
  RUN=answer DATA=answer_sft_v1 python train_lora.py   → answer_lora/, answer_merged/, train_stats_answer.json
보통은 run_experiment.py가 불러 준다. 학습과 vLLM 평가는 GPU 메모리를 나눠 쓰지 않도록 따로 실행한다.

손실은 모델이 쓰는 부분(assistant 차례)에만 건다. 질문·도구 결과·설명서는 입력일 뿐이다.
메모리: 어휘가 15만 개라 모든 위치의 출력(logits)을 만들면 긴 입력에서 수 GB가 든다
→ 정답 위치에서만 출력을 계산한다 (라우터 1차 학습에서 2GB 할당 실패를 겪음).
"""
import glob
import json
import math
import os
import random
import time

# GPU 1장만 쓴다. 2장이 보이면 Trainer가 DataParallel로 감싸는데, device_map으로 올린 PEFT 모델과 잘 맞지 않는다.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# 메모리 조각화 완화 (학습은 vLLM을 쓰지 않으므로 이 설정과 충돌 없음). torch import 전에.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

RUN = os.environ.get("RUN", "router")
DATA = os.environ.get("DATA", "router_sft_v1")
BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
EPOCHS = float(os.environ.get("EPOCHS", 2))
LR = float(os.environ.get("LR", 2e-4))
# 실효 배치 16. 라우터 1차: 4×4에서 메모리 부족 → 2×8
BATCH, GRAD_ACC = int(os.environ.get("BATCH", 2)), int(os.environ.get("GRAD_ACC", 8))
MAX_LEN = int(os.environ.get("MAX_LEN", 4096))
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
SEED = 0


def find_data():
    pat = f"drug-agent/data/train/{DATA}/train.jsonl"
    hits = glob.glob(f"/kaggle/input/**/{pat}", recursive=True) \
        or glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", pat))
    assert hits, f"{DATA}/train.jsonl을 찾지 못했습니다"
    d = os.path.dirname(hits[0])
    read = lambda n: [json.loads(line) for line in open(os.path.join(d, n), encoding="utf-8")]  # noqa: E731
    return read("train.jsonl"), read("valid.jsonl")


def encode(tok, row):
    """대화 전체를 토큰화하고, assistant 차례의 토큰에만 정답(label)을 둔다.
    채팅 템플릿은 앞부분이 그대로 이어지므로, 메시지를 하나씩 늘려 가며 길이 차이로 각 메시지의 범위를 찾는다."""
    msgs, tools = row["messages"], row.get("tools")
    ids, labels = [], []
    for k in range(1, len(msgs) + 1):
        if msgs[k - 1]["role"] == "assistant":
            prompt = tok.apply_chat_template(msgs[:k - 1], tools=tools, add_generation_prompt=True, tokenize=False)
            full = tok.apply_chat_template(msgs[:k], tools=tools, tokenize=False)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tok(full, add_special_tokens=False)["input_ids"]
            assert f_ids[:len(ids)] == ids, "템플릿 앞부분이 이어지지 않습니다"
            labels += [-100] * (len(p_ids) - len(ids)) + f_ids[len(p_ids):]
            ids = f_ids
    return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"])
        lab[i, :L] = torch.tensor(b["labels"])
        att[i, :L] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def label_only_loss(model, inputs, num_items_in_batch=None):
    """정답 위치에서만 lm_head를 계산한 교차 엔트로피 (다음 토큰 예측: 위치 t의 출력으로 t+1을 맞힘)."""
    core = model.get_base_model()  # LoRA가 끼워진 Qwen2ForCausalLM
    h = core.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).last_hidden_state
    target = inputs["labels"][:, 1:]
    mask = target != -100
    logits = core.lm_head(h[:, :-1][mask]).float()
    total = F.cross_entropy(logits, target[mask], reduction="sum")
    denom = num_items_in_batch if num_items_in_batch is not None else mask.sum()
    return total / denom


def main():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    class LabelOnlyTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss = label_only_loss(model, inputs, num_items_in_batch)
            return (loss, {"loss": loss}) if return_outputs else loss

    random.seed(SEED)
    torch.manual_seed(SEED)
    train, valid = find_data()
    tok = AutoTokenizer.from_pretrained(BASE)
    t0 = time.time()
    tr, va = [encode(tok, r) for r in train], [encode(tok, r) for r in valid]
    n_long = sum(len(x["input_ids"]) > MAX_LEN for x in tr + va)
    tr = [x for x in tr if len(x["input_ids"]) <= MAX_LEN]  # 자르면 끝의 정답이 잘리므로 긴 것은 뺀다
    va = [x for x in va if len(x["input_ids"]) <= MAX_LEN]
    lens = sorted(len(x["input_ids"]) for x in tr)
    print(f"[{RUN}] 학습 {len(tr)} / 검증 {len(va)} (MAX_LEN {MAX_LEN} 넘어 뺀 것 {n_long}), "
          f"토큰 길이 중앙 {lens[len(lens) // 2]} 최대 {lens[-1]}, "
          f"정답 토큰 비율 {sum(sum(l != -100 for l in x['labels']) for x in tr) / sum(lens):.3f}, {time.time() - t0:.0f}초",
          flush=True)

    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map={"": 0})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"],
                                             task_type="CAUSAL_LM"))
    for p in model.parameters():  # 학습하는 LoRA 가중치는 fp32로 (fp16 그대로면 'unscale FP16 gradients' 오류)
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    steps = math.ceil(len(tr) / (BATCH * GRAD_ACC) * EPOCHS)
    args = TrainingArguments(
        output_dir=os.path.join(OUT, f"{RUN}_lora_ckpt"), per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACC, num_train_epochs=EPOCHS,
        learning_rate=LR, lr_scheduler_type="cosine", warmup_ratio=0.05, weight_decay=0.0,
        fp16=True, logging_steps=10, eval_strategy="steps", eval_steps=max(steps // 6, 1), save_strategy="no",
        prediction_loss_only=True, report_to=[], seed=SEED, dataloader_num_workers=2, remove_unused_columns=False)
    trainer = LabelOnlyTrainer(model=model, args=args, train_dataset=tr, eval_dataset=va,
                               data_collator=lambda b: collate(b, tok.pad_token_id or tok.eos_token_id))
    t0 = time.time()
    trainer.train()
    train_sec = time.time() - t0
    ev = trainer.evaluate()
    adapter_dir = os.path.join(OUT, f"{RUN}_lora")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)

    # 기본 모델에 합쳐 저장 → vLLM에서 그대로 불러 평가 (LoRA 가중치를 fp16으로 되돌린 뒤 합침)
    # MERGE=0: 합치지 않는다 (어댑터를 vLLM에 얹어 평가. 합친 모델은 6GB라 여러 개면 Kaggle 디스크 20GB가 모자람)
    if os.environ.get("MERGE", "1") == "1":
        model = model.half()
        merged = model.merge_and_unload()
        merged_dir = os.path.join(OUT, f"{RUN}_merged")
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tok.save_pretrained(merged_dir)
    stats = {"run": RUN, "data": DATA, "base": BASE, "n_train": len(tr), "n_valid": len(va), "n_too_long": n_long,
             "epochs": EPOCHS, "lr": LR, "batch": f"{BATCH}x{GRAD_ACC}",
             "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT},
             "max_len": MAX_LEN, "steps": steps, "train_sec": round(train_sec, 1), "eval_loss": ev.get("eval_loss"),
             "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
             "log": trainer.state.log_history, "gpu": torch.cuda.get_device_name(0)}
    with open(os.path.join(OUT, f"train_stats_{RUN}.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "log"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
