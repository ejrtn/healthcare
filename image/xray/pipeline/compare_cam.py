"""같은 사진에서 CNN과 ViT가 어디를 보는지 나란히 비교: NIH test + Grad-CAM.

질병마다 한 줄, 한 칸 = [원본 | CNN Grad-CAM | ViT Grad-CAM], 칸 위에 두 모델의 확률.
사진은 고르지 않고 그 질병이 있는(정답 1) 사진 중에서 seed로 무작위로 뽑는다 (한쪽에 유리한 사진만 고르지 않게).
Grad-CAM 계산은 errors.py와 같다 (ConvNeXt 마지막 단계 7x7, ViT 마지막 블록 조각 14x14).

  python compare_cam.py --cnn <CNN 결과 폴더> --cnn-ckpt <CNN best.pt> --vit <ViT 결과 폴더> --vit-ckpt <ViT best.pt> \
      --labels Pneumothorax Cardiomegaly Effusion --k 3 --data-root <nih_test_224.npy 폴더> --out <폴더>

결과: --out 폴더에 compare_cam_<라벨들>.png 와 같은 이름의 .csv (고른 사진과 두 모델의 확률)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

import data
from errors import grad_cam
from models import build_model, build_transforms


def load(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model, _ = build_model(ck["model"], len(ck["labels"]), ck["img_size"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    return model, build_transforms(model, ck["img_size"], train=False), ck["labels"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", required=True, help="CNN 결과 폴더 (preds_nih_test.csv)")
    ap.add_argument("--cnn-ckpt", required=True)
    ap.add_argument("--vit", required=True, help="ViT 결과 폴더 (preds_nih_test.csv)")
    ap.add_argument("--vit-ckpt", required=True)
    ap.add_argument("--labels", nargs="+", default=["Pneumothorax", "Cardiomegaly", "Effusion"],
                    choices=data.COMMON_LABELS)
    ap.add_argument("--k", type=int, default=3, help="질병마다 사진 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", default=data.DEFAULT_ROOT)
    ap.add_argument("--out", default="/kaggle/working/compare_cam")
    args = ap.parse_args()

    meta_path = os.path.join(args.data_root, "nih_test_224.csv")
    if not os.path.exists(meta_path):  # 로컬에 받은 묶음은 같은 내용이 .txt로 저장돼 있음
        meta_path = meta_path[:-4] + ".txt"
    meta = pd.read_csv(meta_path)[["Full_Path", "row", "Image Index", "View Position", "Patient Age", "Patient Gender"]]
    pc = pd.read_csv(os.path.join(args.cnn, "preds_nih_test.csv"))
    pv = pd.read_csv(os.path.join(args.vit, "preds_nih_test.csv"))
    assert (pc["img_path"] == pv["img_path"]).all(), "두 예측 CSV의 사진 순서가 다름"
    df = pc.merge(meta, left_on="img_path", right_on="Full_Path", how="left", validate="one_to_one")
    assert df["row"].notna().all(), "예측 CSV와 nih_test_224의 사진 경로가 맞지 않음"
    for lab in args.labels:
        df[f"vit_{lab}"] = pv[f"p_{lab}"].to_numpy()

    sel = pd.concat([df[df[f"y_{lab}"] == 1].sample(args.k, random_state=args.seed).assign(label=lab)
                     for lab in args.labels])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arr = np.load(os.path.join(args.data_root, "nih_test_224.npy"), mmap_mode="r")
    imgs = [np.asarray(arr[int(r)]) for r in sel["row"]]
    cams = {}
    for name, ck in (("cnn", args.cnn_ckpt), ("vit", args.vit_ckpt)):
        model, tf, labels = load(ck, device)
        out = []
        for (_, r), im in zip(sel.iterrows(), imgs):
            x = tf(Image.fromarray(im).convert("RGB")).unsqueeze(0).to(device)
            cam, p = grad_cam(model, x, labels.index(r["label"]))
            saved = r[f"p_{r['label']}"] if name == "cnn" else r[f"vit_{r['label']}"]
            assert abs(float(p[0]) - saved) < 0.01, f"{name} 다시 계산한 확률이 저장된 값과 다름"
            out.append(cam[0])
        cams[name] = out
        del model

    rows, k = len(args.labels), args.k
    fig, axes = plt.subplots(rows, k * 3, figsize=(k * 3 * 2.1, rows * 2.75), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for n, ((_, r), im) in enumerate(zip(sel.iterrows(), imgs)):
        i, j = args.labels.index(r["label"]), n % k
        lab = r["label"]
        big = lambda c: np.array(Image.fromarray((c * 255).astype(np.uint8)).resize(im.shape[::-1], Image.BILINEAR))
        a0, a1, a2 = axes[i, j * 3], axes[i, j * 3 + 1], axes[i, j * 3 + 2]
        for a in (a0, a1, a2):
            a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a1.imshow(big(cams["cnn"][n]), cmap="jet", alpha=0.4, vmin=0, vmax=255)
        a2.imshow(big(cams["vit"][n]), cmap="jet", alpha=0.4, vmin=0, vmax=255)
        a0.set_title((f"{lab}\n" if j == 0 else "\n") + f"{r['Image Index']}  {r['View Position']} {r['Patient Age']}{r['Patient Gender']}",
                     fontsize=8, loc="left")
        a1.set_title(f"CNN  p={r[f'p_{lab}']:.2f}", fontsize=8, loc="left")
        a2.set_title(f"ViT  p={r[f'vit_{lab}']:.2f}", fontsize=8, loc="left")
    fig.suptitle("Same NIH test image: ConvNeXt-T (CNN) vs ViT-S/16 Grad-CAM  "
                 f"(positives sampled at random, seed {args.seed})", fontsize=11)
    fig.tight_layout()

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, "compare_cam_" + "_".join(args.labels))
    fig.savefig(stem + ".png", dpi=110)
    sel[["label", "Image Index", "View Position", "Patient Age", "Patient Gender"]].assign(
        p_cnn=[r[f"p_{r['label']}"] for _, r in sel.iterrows()],
        p_vit=[r[f"vit_{r['label']}"] for _, r in sel.iterrows()]).to_csv(stem + ".csv", index=False)
    print(f"[saved] {stem}.png  ({len(sel)}장)")


if __name__ == "__main__":
    main()
