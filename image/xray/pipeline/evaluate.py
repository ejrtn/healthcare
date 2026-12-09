"""학습이 끝난 모델을 test 세트에서 평가.

  nih_test        NIH 공식 test 약 2.5만 장
  nih_train       NIH train 약 8.6만 장
  chexpert_valid  CheXpert 공식 valid 정면 약 200장 — 전문의 합의 라벨, 작지만 정확
  chexpert_train  CheXpert train 정면 — 라벨이 보고서에서 자동 추출됨
  (CheXpert의 -1 불확실 라벨은 평가에서 제외)

CheXpert로 학습했다면(기본) NIH 두 세트가 '다른 병원' 외부 test, CheXpert valid가
'같은 병원' test가 된다. 학습에 쓴 세트는 자동으로 건너뛴다.
평가는 두 데이터셋에 모두 있는 질병 7개(COMMON_LABELS)만 본다.

  python evaluate.py --ckpt /kaggle/working/xray_runs/chexpert_convnext_tiny_f1_s42/best.pt

결과: 체크포인트 폴더에 preds_<세트>.csv (이미지별 확률) 와 eval_results.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import data
from metrics import bootstrap_ci, mean_auc, per_label_auc
from models import build_model, build_transforms
from train import predict

SETS = {
    "nih_test": ("nih", "test"),
    "nih_train": ("nih", "train"),   # CheXpert로 학습한 모델에서만 test로 사용 (NIH로 학습했으면 자동 제외)
    "chexpert_valid": ("chexpert", "valid"),
    "chexpert_train": ("chexpert", "train"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    # nih_train(8.6만 장)은 시간이 오래 걸려 기본에서 뺌. 필요하면 --sets에 추가
    ap.add_argument("--sets", nargs="+", default=["nih_test", "chexpert_valid"], choices=list(SETS))
    ap.add_argument("--out-dir", default=None,
                    help="결과 저장 폴더 (기본: ckpt와 같은 폴더. ckpt가 Kaggle input이면 /kaggle/working 아래로 지정)")
    ap.add_argument("--data-root", default=data.DEFAULT_ROOT)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="빠른 확인용")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model_labels, img_size = ck["labels"], ck["img_size"]
    train_set = ck["args"]["train_set"]
    model, _ = build_model(ck["model"], len(model_labels), img_size, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).to(memory_format=torch.channels_last)
    tf = build_transforms(model, img_size, train=False)
    out_dir = args.out_dir or os.path.dirname(args.ckpt)
    os.makedirs(out_dir, exist_ok=True)

    res_path = os.path.join(out_dir, "eval_results.json")
    results = json.load(open(res_path, encoding="utf-8")) if os.path.exists(res_path) else {}
    results["_model"] = {"model": ck["model"], "train_set": train_set,
                         "best_epoch": ck["epoch"], "val_mean_auc": ck["val_mean_auc"]}

    for set_name in args.sets:
        ds_name, split = SETS[set_name]
        if ds_name == train_set and split == "train":
            print(f"[skip] {set_name}: 학습에 쓴 데이터라 test가 아님")
            continue
        # 평가 라벨: 불확실(-1)은 항상 제외
        df, ds_labels = data.load(ds_name, args.data_root, split, uncertain="ignore", size=img_size)
        if args.limit:
            df = df.sample(n=min(args.limit, len(df)), random_state=0).reset_index(drop=True)
        labels = [l for l in model_labels if l in ds_labels]
        idx = [model_labels.index(l) for l in labels]
        common = [l for l in data.COMMON_LABELS if l in labels]
        print(f"[{set_name}] {len(df)}장, 평가 라벨 {len(labels)}개 (공통 {len(common)}개)")

        loader = DataLoader(data.XrayDataset(df, labels, tf), batch_size=args.bs,
                            shuffle=False, num_workers=args.workers, pin_memory=amp)
        Y, P_all = predict(model, loader, device, amp)
        P = P_all[:, idx]

        pred = pd.DataFrame({"img_path": df["img_path"], "patient": df["patient"]})
        for j, l in enumerate(labels):
            pred[f"y_{l}"] = Y[:, j]
            pred[f"p_{l}"] = P[:, j]
        pred.to_csv(os.path.join(out_dir, f"preds_{set_name}.csv"), index=False)

        aucs = per_label_auc(Y, P, labels)
        ci, _ = bootstrap_ci(Y, P, labels, args.n_boot, groups=df["patient"].to_numpy())
        ci_idx = [labels.index(l) for l in common]
        _, common_ci = bootstrap_ci(Y[:, ci_idx], P[:, ci_idx], common, args.n_boot,
                                    groups=df["patient"].to_numpy())
        n_pos = {l: int(np.nansum(Y[:, j])) for j, l in enumerate(labels)}
        results[set_name] = {
            "n_images": len(df), "n_patients": int(df["patient"].nunique()),
            "mean_auc_all": mean_auc(aucs),
            "mean_auc_common": mean_auc({l: aucs[l] for l in common}),
            "mean_auc_common_ci95": common_ci,
            "per_label": {l: {"auc": aucs[l], "ci95": ci[l], "n_pos": n_pos[l]} for l in labels},
        }
        r = results[set_name]
        print(f"   mAUC 전체 {r['mean_auc_all']:.4f} | 공통7 {r['mean_auc_common']:.4f} "
              f"[{common_ci[0]:.4f}, {common_ci[1]:.4f}]")
        for l in common:
            a = aucs[l]
            print(f"     {l:<14} {a if a is None else round(a, 4)}  (양성 {n_pos[l]})")

    with open(res_path, "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=2)
    print(f"[saved] {res_path}")


if __name__ == "__main__":
    main()
