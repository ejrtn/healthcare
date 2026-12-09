"""맞힌 사진과 틀린 사진을 한 그림에서 비교: NIH test + 모델이 본 곳(Grad-CAM).

한 질병에 대해 4줄 (--kinds로 고를 수 있음). 같은 --view 조건에서 고르므로 줄끼리 바로 비교할 수 있다.
                 모델: 있음(확률 높음)   모델: 없음(확률 낮음)
  정답 있음      tp (맞힘)               fn (놓침)
  정답 없음      fp (오탐)               tn (맞힘)
  tp/fp는 확률이 가장 높은 순, fn/tn은 가장 낮은 순으로 k장.
--view AP|PA: 촬영 방식을 제한 (AP = 누워서 이동식 촬영, PA = 서서 촬영)

그림 한 칸 = [원본 | Grad-CAM 겹친 그림], 위에 확률, 촬영 방식, 나이·성별, NIH 라벨 전체(공통 7개 밖의 질병 포함).
  Grad-CAM: 그 질병 점수를 올리는 데 기여한 곳이 빨갛게. 폐 안이면 병변을 본 것,
            글자·튜브·테두리·사진 밖 여백이면 지름길 의심.
  ConvNeXt는 마지막 단계(7x7), ViT는 마지막 블록에 들어가는 조각(14x14)에서 계산한다.

  python errors.py --run <결과 폴더(best.pt, preds_nih_test.csv)> --label Edema --view AP

결과: --out 폴더에 errors_<run>_<label>_<view>.png 와 같은 이름의 .csv (고른 사진 목록, kind 열 포함)
"""
import argparse
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

import data
from models import build_model, build_transforms


KINDS = {  # kind: (정답, 확률 높은 순이면 True)
    "tp": (1, True), "fn": (1, False), "fp": (0, True), "tn": (0, False),
}
KIND_TXT = {"tp": "TP: label=1, high p (correct)", "fn": "FN: label=1, low p (missed)",
            "fp": "FP: label=0, high p (false alarm)", "tn": "TN: label=0, low p (correct)"}


def pick(df, label, kind, view, k):
    if view != "all":
        df = df[df["View Position"] == view]
    y_true, high = KINDS[kind]
    sel = df[df[f"y_{label}"] == y_true].sort_values(f"p_{label}", ascending=not high)
    return sel.head(k).assign(kind=kind)


def cam_layer(model):
    """Grad-CAM을 계산할 층과, 그 출력을 (B, C, H, W)로 바꾸는 함수."""
    if hasattr(model, "stages"):  # ConvNeXt: (B, C, 7, 7)
        return model.stages[-1], lambda a: a
    # ViT: 마지막 블록의 입력 조각들. 블록 '출력'에서 재면 분류에 쓰는 CLS 칸만 기울기를 받아 지도가 비므로 입력(norm1)에서 잰다.
    n_pre = getattr(model, "num_prefix_tokens", 1)

    def to_map(a):
        a = a[:, n_pre:]
        s = int(round(a.shape[1] ** 0.5))
        return a.reshape(a.shape[0], s, s, a.shape[2]).permute(0, 3, 1, 2)
    return model.blocks[-1].norm1, to_map


def grad_cam(model, x, idx):
    layer, to_map = cam_layer(model)
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        a = store["a"]
        g, = torch.autograd.grad(logits[:, idx].sum(), a)
    finally:
        h1.remove()
    a, g = to_map(a.detach()), to_map(g)
    w = g.mean(dim=(2, 3), keepdim=True)              # 채널별 중요도
    cam = torch.relu((w * a).sum(1))                  # (B, H, W)
    cam = cam / cam.flatten(1).max(1).values.clamp(min=1e-8)[:, None, None]
    prob = torch.sigmoid(logits[:, idx]).detach()
    return cam.cpu().numpy(), prob.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="best.pt와 preds_nih_test.csv가 있는 폴더")
    ap.add_argument("--label", default="Edema", choices=data.COMMON_LABELS)
    ap.add_argument("--kinds", nargs="+", default=["tp", "fp", "fn", "tn"], choices=list(KINDS))
    ap.add_argument("--view", default="all", choices=["all", "AP", "PA"])
    ap.add_argument("--k", type=int, default=4, help="줄(kind)마다 사진 수")
    ap.add_argument("--data-root", default=data.DEFAULT_ROOT, help="nih_test_224.npy/.csv가 있는 폴더")
    ap.add_argument("--out", default="/kaggle/working/errors")
    args = ap.parse_args()

    run = os.path.basename(args.run.rstrip("/\\"))
    preds = pd.read_csv(os.path.join(args.run, "preds_nih_test.csv"))
    meta = pd.read_csv(os.path.join(args.data_root, "nih_test_224.csv"))
    for c in ("View Position", "Patient Age", "Patient Gender"):
        if c not in meta:
            meta[c] = "?"
    meta = meta[["Full_Path", "row", "Image Index", "Finding Labels",
                 "View Position", "Patient Age", "Patient Gender"]]
    df = preds.merge(meta, left_on="img_path", right_on="Full_Path", how="left", validate="one_to_one")
    assert df["row"].notna().all(), "예측 CSV와 nih_test_224.csv의 사진 경로가 맞지 않음"
    sel = pd.concat([pick(df, args.label, k, args.view, args.k) for k in args.kinds])
    if sel.empty:
        raise SystemExit("조건에 맞는 사진이 없습니다.")
    # 비교 기준: 이 조건(view)에서 질병 있음/없음 사진 수
    base = df if args.view == "all" else df[df["View Position"] == args.view]
    print(f"[{run} | {args.label} | view={args.view}] 있음 {int((base[f'y_{args.label}'] == 1).sum())}장, "
          f"없음 {int((base[f'y_{args.label}'] == 0).sum())}장")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(os.path.join(args.run, "best.pt"), map_location="cpu", weights_only=False)
    model, _ = build_model(ck["model"], len(ck["labels"]), ck["img_size"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model = model.to(device).eval()
    tf = build_transforms(model, ck["img_size"], train=False)
    idx = ck["labels"].index(args.label)

    arr = np.load(os.path.join(args.data_root, "nih_test_224.npy"), mmap_mode="r")
    imgs = [np.asarray(arr[int(r)]) for r in sel["row"]]
    x = torch.stack([tf(Image.fromarray(im).convert("RGB")) for im in imgs]).to(device)
    cams, probs = grad_cam(model, x, idx)
    # 예측 CSV의 확률과 다시 계산한 확률이 같은지 (사진·모델을 제대로 짝지었는지 확인)
    gap = np.abs(probs - sel[f"p_{args.label}"].to_numpy()).max()
    print(f"[check] 저장된 확률과 다시 계산한 확률 최대 차이 {gap:.4f} (AMP 때문에 0.01 이내면 정상)")

    # 줄 = kind (tp, fp, fn, tn), 칸 = [원본 | Grad-CAM] 짝 k개. 그림 글자는 영어 (Kaggle에 한글 글꼴 없음)
    kinds = [k for k in args.kinds if (sel["kind"] == k).any()]
    fig, axes = plt.subplots(len(kinds), args.k * 2, figsize=(args.k * 2 * 2.3, len(kinds) * 3.0),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    pos = {k: 0 for k in kinds}
    for (_, r), im, cam in zip(sel.iterrows(), imgs, cams):
        i, j = kinds.index(r["kind"]), pos[r["kind"]]
        pos[r["kind"]] += 1
        a0, a1 = axes[i, j * 2], axes[i, j * 2 + 1]
        a0.imshow(im, cmap="gray", vmin=0, vmax=255)
        a1.imshow(im, cmap="gray", vmin=0, vmax=255)
        cam_big = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(im.shape[::-1], Image.BILINEAR))
        a1.imshow(cam_big, cmap="jet", alpha=0.4, vmin=0, vmax=255)
        a0.set_title(f"{KIND_TXT[r['kind']]}\n{r['Image Index']}" if j == 0 else r["Image Index"],
                     fontsize=7, loc="left")
        cap = (f"p={r[f'p_{args.label}']:.2f}  {r['View Position']}  {r['Patient Age']}{r['Patient Gender']}\n"
               + "\n".join(textwrap.wrap(str(r["Finding Labels"]), 28)))
        a1.set_title(cap, fontsize=7, loc="left")
    fig.suptitle(f"{run} | {args.label} | view={args.view}  (left: image, right: Grad-CAM)", fontsize=11)
    fig.tight_layout()

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"errors_{run}_{args.label}_{args.view}")
    fig.savefig(stem + ".png", dpi=110)
    sel[["kind", "Image Index", "Finding Labels", "View Position", "Patient Age", "Patient Gender",
         f"y_{args.label}", f"p_{args.label}"]].to_csv(stem + ".csv", index=False)
    print(f"[saved] {stem}.png  ({len(sel)}장)")


if __name__ == "__main__":
    main()
