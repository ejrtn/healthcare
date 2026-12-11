"""한 데이터셋으로 전이학습.

예) CheXpert로 CNN(ConvNeXt-T) 학습
  python train.py --model convnext_tiny --train-set chexpert
예) CheXpert로 Transformer(ViT-S/16) 학습
  python train.py --model vit_small --train-set chexpert

학습 데이터의 10%를 환자 단위로 떼어 검증(모델 선택)에 쓴다.
test 세트(NIH 공식 test, CheXpert)는 여기서 전혀 보지 않는다 → evaluate.py에서만 사용.

2단계 학습
  1단계 (--freeze-epochs): 사전학습 몸통은 고정, 새 분류 헤드만 학습
  2단계: 전체를 풀고 몸통은 작은 lr, 헤드는 큰 lr로 미세조정 (warmup + cosine)

처음부터 학습 (--no-pretrained): ImageNet 가중치 없이 무작위에서 시작. 1단계 없이 바로 전체 학습.
  python train.py --model convnext_tiny --no-pretrained --epochs 30
  → 실행 이름 chexpert_convnext_tiny_scratch_s42

seed 반복 (학습 무작위성만 바꾸고 검증 분할은 seed 42와 같게)
  python train.py --model convnext_tiny --seed 43 --split-seed 42   → chexpert_convnext_tiny_f1_s43

나눠서 학습 (Kaggle 세션 12시간 제한)
  매 epoch 끝, 그리고 --time-limit-hours가 지난 순간(epoch 중간이라도) last.pt를 저장한다.
  last.pt = 모델 + optimizer + 몇 번째 epoch의 몇 번째 batch까지 했는지.
  다음 세션에서 --resume <이전 last.pt> 로 멈춘 batch부터 이어서 학습한다.
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import data
from metrics import mean_auc, per_label_auc
from models import (build_model, build_transforms, head_parameters, masked_bce,
                    set_backbone_trainable)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="convnext_tiny", help="convnext_tiny | vit_small | timm 모델 이름")
    ap.add_argument("--train-set", default="chexpert", choices=["nih", "chexpert"])
    ap.add_argument("--data-root", default=data.DEFAULT_ROOT)
    ap.add_argument("--out-dir", default="/kaggle/working/xray_runs")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--freeze-epochs", type=int, default=1)
    ap.add_argument("--no-pretrained", action="store_true",
                    help="ImageNet 가중치 없이 무작위에서 처음부터 학습 (1단계는 자동으로 끔, 실행 이름에 _scratch)")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4, help="몸통(backbone) lr")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--uncertain", default="ignore", choices=["ignore", "ones", "zeros"],
                    help="CheXpert로 학습할 때 -1(불확실) 라벨 처리")
    ap.add_argument("--pos-weight", default="none", choices=["none", "log"],
                    help="log: 양성이 드문 라벨에 log(1+음성/양성) 가중치")
    ap.add_argument("--labels", default="common", choices=["common", "all"],
                    help="common: 두 데이터셋 공통 질병 7개만 학습 / all: 학습 데이터셋의 14개 전부")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=None,
                    help="검증셋 환자 분할 seed (없으면 --seed). seed 반복에서 분할은 고정하고 학습 무작위성만 바꿀 때 42")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="빠른 확인용: 앞에서 N장만 사용")
    ap.add_argument("--resume", default=None, help="이전 세션의 last.pt 경로 → 이어서 학습")
    ap.add_argument("--time-limit-hours", type=float, default=10.5,
                    help="이 시간이 지나면 epoch 중간이라도 저장하고 멈춤 (Kaggle 12시간 제한 대비, 검증·저장 여유 포함)")
    ap.add_argument("--log-every", type=int, default=50, help="N step마다 속도·남은 시간 출력")
    ap.add_argument("--no-preload", action="store_true",
                    help="배열 파일을 메모리에 통째로 올리지 않고 디스크에서 필요한 부분만 읽음 (메모리 부족할 때)")
    return ap.parse_args()


class EpochSampler(torch.utils.data.Sampler):
    """epoch마다 (seed, epoch)로 정해지는 순서로 섞는다.
    같은 epoch은 항상 같은 순서 → 중간에 멈춰도 start_batch부터 정확히 이어서 학습 가능."""

    def __init__(self, n, bs, seed):
        self.n, self.bs, self.seed = n, bs, seed
        self.epoch, self.start = 0, 0

    def set_epoch(self, epoch, start_batch=0):
        self.epoch, self.start = epoch, start_batch

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        perm = torch.randperm(self.n, generator=g).tolist()
        return iter(perm[self.start * self.bs:])

    def __len__(self):
        return self.n - self.start * self.bs


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def lr_factor(step, freeze_steps, total_steps, warmup_frac):
    """1단계는 1.0 고정, 2단계는 짧은 warmup 후 cosine으로 0까지."""
    if step < freeze_steps:
        return 1.0
    s = step - freeze_steps
    n = max(1, total_steps - freeze_steps)
    warm = max(1, int(n * warmup_frac))
    if s < warm:
        return (s + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, n - warm)))


def main():
    t_start = time.time()
    args = parse_args()
    ck = None
    if args.resume:
        # 이어서 학습: 학습 설정은 이전 세션 것을 그대로 쓴다 (경로·시간 관련 인자만 이번 값)
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        keep = {k: getattr(args, k) for k in
                ("resume", "time_limit_hours", "out_dir", "data_root", "workers", "log_every", "no_preload")}
        args = argparse.Namespace(**{**ck["args"], **keep})
        args.no_pretrained = getattr(args, "no_pretrained", False)  # 옵션 추가 전 체크포인트 대비
        print(f"[resume] {args.resume}")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    gpu = torch.cuda.get_device_name(0) if amp else "없음 → CPU로 학습 (매우 느림! Accelerator 설정 확인)"
    print(f"[device] {device} | GPU {gpu} | CPU {os.cpu_count()}개 | workers {args.workers}", flush=True)

    if args.no_pretrained and args.freeze_epochs:
        # 몸통도 무작위라 고정해 둘 '좋은 특징'이 없다 → 처음부터 전체를 학습
        print(f"[scratch] 사전학습 없음 → --freeze-epochs {args.freeze_epochs}를 0으로 바꿈")
        args.freeze_epochs = 0

    # f = 헤드만 학습하는 epoch 수 → FT(f0) / LP-FT(f1) / LP(f=epochs) 결과가 서로 덮어쓰지 않게
    tag = "scratch" if args.no_pretrained else f"f{args.freeze_epochs}"
    run = args.run_name or f"{args.train_set}_{args.model}_{tag}_s{args.seed}"
    out = os.path.join(args.out_dir, run)
    os.makedirs(out, exist_ok=True)
    if ck:
        # 이전 세션 폴더(Kaggle input, 읽기 전용)의 best.pt를 이번 출력 폴더로 복사해 이어서 관리
        prev_best = os.path.join(os.path.dirname(args.resume), "best.pt")
        if os.path.exists(prev_best) and os.path.abspath(prev_best) != os.path.abspath(os.path.join(out, "best.pt")):
            shutil.copy(prev_best, os.path.join(out, "best.pt"))

    # ---- 데이터 ----
    df, labels = data.load(args.train_set, args.data_root, "train", args.uncertain, args.img_size)
    if args.labels == "common":
        # 공통 7개만 출력으로 둔다. 다른 질병만 있는 사진은 7개 모두 음성인 사진이 된다.
        labels = [l for l in data.COMMON_LABELS if l in labels]
    print(f"[labels] {len(labels)}개: {labels}")
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=args.seed).reset_index(drop=True)
    split_seed = args.seed if getattr(args, "split_seed", None) is None else args.split_seed
    tr_df, va_df = data.patient_split(df, args.val_frac, split_seed)
    va_df[["img_path", "patient"]].to_csv(os.path.join(out, "val_split.csv"), index=False)
    print(f"[data] {args.train_set} train {len(tr_df)}장 / val {len(va_df)}장 "
          f"(환자 {tr_df.patient.nunique()} / {va_df.patient.nunique()}명)")

    # ---- 모델 ----
    model, full_name = build_model(args.model, len(labels), args.img_size,
                                   pretrained=not args.no_pretrained)
    model = model.to(device).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    init = "무작위(처음부터)" if args.no_pretrained else "ImageNet 사전학습"
    print(f"[model] {full_name}  params {n_params / 1e6:.1f}M  시작 가중치: {init}")

    if not args.no_preload:
        data.preload(tr_df["npy"].iloc[0])  # train과 val은 같은 파일
    tr_sampler = EpochSampler(len(tr_df), args.bs, args.seed)
    tr_loader = DataLoader(
        data.XrayDataset(tr_df, labels, build_transforms(model, args.img_size, True)),
        batch_size=args.bs, sampler=tr_sampler, num_workers=args.workers,
        pin_memory=amp, drop_last=True)
    va_loader = DataLoader(
        data.XrayDataset(va_df, labels, build_transforms(model, args.img_size, False)),
        batch_size=args.bs * 2, shuffle=False, num_workers=args.workers, pin_memory=amp)

    pos_weight = None
    if args.pos_weight == "log":
        y = tr_df[labels].to_numpy(dtype=np.float32)
        pos = np.nansum(y, 0)
        neg = np.sum(~np.isnan(y), 0) - pos
        pos_weight = torch.tensor(np.log1p(neg / np.maximum(pos, 1)), device=device)

    head_ids = {id(p) for p in head_parameters(model)}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([
        {"params": backbone, "lr": args.lr, "base_lr": args.lr},
        {"params": head_parameters(model), "lr": args.head_lr, "base_lr": args.head_lr},
    ], weight_decay=args.wd)
    scaler = torch.amp.GradScaler(enabled=amp)

    steps_per_epoch = len(tr_df) // args.bs
    total_steps = steps_per_epoch * args.epochs
    freeze_steps = steps_per_epoch * args.freeze_epochs
    limit_sec = args.time_limit_hours * 3600

    # ---- 학습 상태 (이어서 학습이면 복원) ----
    st = {"epoch": 0, "batch": 0, "step": 0, "best": -1.0, "log": [],
          "run_loss": 0.0, "train_sec": 0.0}
    if ck:
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        st = ck["state"]
        del ck
        print(f"[resume] epoch {st['epoch'] + 1}의 batch {st['batch']}/{steps_per_epoch}부터 이어서 학습")

    def save_last():
        # 임시 파일에 쓰고 바꿔서, 저장 중 끊겨도 이전 last.pt는 남게
        tmp = os.path.join(out, "last.pt.tmp")
        torch.save({
            "model": full_name, "labels": labels, "img_size": args.img_size,
            "state_dict": model.state_dict(), "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict(), "state": st, "args": vars(args),
        }, tmp)
        os.replace(tmp, os.path.join(out, "last.pt"))

    def pause():
        save_last()
        print(f"[pause] 경과 {(time.time() - t_start) / 3600:.2f}시간 → 제한 {args.time_limit_hours}시간. "
              f"epoch {st['epoch'] + 1}의 batch {st['batch']}/{steps_per_epoch}에서 저장하고 멈춤.\n"
              f"        다음 세션: python train.py --resume {os.path.join(out, 'last.pt')}", flush=True)
        sys.exit(0)

    # ---- 학습 ----
    while st["epoch"] < args.epochs:
        epoch = st["epoch"]
        frozen = epoch < args.freeze_epochs
        set_backbone_trainable(model, not frozen)
        # 1단계는 몸통을 '고정된 특징 추출기'로 쓴다 (LP-FT 논문의 linear probing과 같게).
        # eval 모드로 두어 dropout·BatchNorm 같은 학습/평가 차이가 생기지 않게 한다. 헤드(Linear)는 모드 영향 없음.
        model.train(not frozen)
        tr_sampler.set_epoch(epoch, st["batch"])
        t0, n_done = time.time(), 0
        for x, y in tr_loader:
            f = lr_factor(st["step"], freeze_steps, total_steps, args.warmup_frac)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = masked_bce(logits.float(), y, pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            st["run_loss"] += loss.item()
            st["step"] += 1
            st["batch"] += 1
            n_done += 1
            if n_done == 1:
                print(f"  [ep {epoch + 1}] 첫 batch까지 {time.time() - t0:.0f}초", flush=True)

            if n_done % args.log_every == 0:
                sec = time.time() - t0
                left = (steps_per_epoch - st["batch"]) * sec / n_done
                print(f"  [ep {epoch + 1} {st['batch']}/{steps_per_epoch}] "
                      f"loss {st['run_loss'] / st['batch']:.4f} | {n_done * args.bs / sec:.0f}장/초 | "
                      f"epoch 남은 시간 약 {left / 60:.0f}분 | 전체 경과 {(time.time() - t_start) / 3600:.2f}시간",
                      flush=True)
            if time.time() - t_start > limit_sec:
                st["train_sec"] += time.time() - t0
                pause()
        st["train_sec"] += time.time() - t0

        t_val = time.time()
        Y, P = predict(model, va_loader, device, amp)
        aucs = per_label_auc(Y, P, labels)
        m = mean_auc(aucs)
        rec = {
            "epoch": epoch + 1, "stage": "head_only" if frozen else "full",
            "train_loss": st["run_loss"] / steps_per_epoch, "val_mean_auc": m,
            "val_auc": aucs, "train_sec": round(st["train_sec"], 1),
            "val_sec": round(time.time() - t_val, 1),
        }
        st["log"].append(rec)
        print(f"[ep {epoch + 1}/{args.epochs} {rec['stage']}] loss {rec['train_loss']:.4f} "
              f"val mAUC {m:.4f}  (학습 {rec['train_sec'] / 60:.0f}분, 검증 {rec['val_sec'] / 60:.0f}분)",
              flush=True)

        if m > st["best"]:
            st["best"] = m
            torch.save({
                "model": full_name, "labels": labels, "img_size": args.img_size,
                "state_dict": model.state_dict(), "epoch": epoch + 1,
                "val_mean_auc": m, "args": vars(args),
            }, os.path.join(out, "best.pt"))

        with open(os.path.join(out, "train_log.json"), "w", encoding="utf-8") as fp:
            json.dump({"run": run, "model": full_name, "params_M": n_params / 1e6,
                       "n_train": len(tr_df), "n_val": len(va_df), "best_val_mean_auc": st["best"],
                       "args": vars(args), "epochs": st["log"]}, fp, ensure_ascii=False, indent=2)

        st.update(epoch=epoch + 1, batch=0, run_loss=0.0, train_sec=0.0)
        save_last()
        if time.time() - t_start > limit_sec and st["epoch"] < args.epochs:
            pause()

    print(f"[done] best val mAUC {st['best']:.4f} → {out}/best.pt", flush=True)


if __name__ == "__main__":
    main()
