"""원본 이미지 → 224x224 흑백 배열 파일 (NIH, CheXpert 모두). CPU만 사용.

왜: 학습 때마다 작은 이미지 파일 수십만 개를 열고 압축을 풀고 줄이면 GPU보다 파일 읽기가
    병목이 된다. 원본에서 한 번만 줄여 세트마다 배열 파일 하나로 저장하고, 학습·평가는 이것만 읽는다.
원본 이미지와 CSV는 읽기만 하고 바꾸지 않는다. 결과는 언제든 다시 만들 수 있다.

줄이는 방법 (--resize)
  pad     : 비율을 유지한 채 긴 변을 224로 줄이고, 남는 곳은 검은색으로 채움 (기본)
            CheXpert는 사진마다 비율이 달라 늘려 맞추면 심장·흉곽 비율이 바뀐다 (심비대 판단에 영향)
  stretch : 비율 무시하고 224x224로 늘려 맞춤 (이전 320 전처리와 같은 방식)
  NIH 원본은 정사각형(1024x1024)이라 두 방식 결과가 같다.

  python preprocess.py --out /kaggle/working/xray224

결과 (out 폴더, 세트마다)
  <세트>_224.npy   (N, 224, 224) uint8 흑백
  <세트>_224.csv   원본 CSV의 열 + Full_Path + row(npy에서 몇 번째인지)
  preview_<세트>.png  앞 8장 미리보기 (줄인 결과 눈으로 확인용)
  세트: nih_train(공식 train_val), nih_test(공식 test), chexpert_train, chexpert_valid (CheXpert는 정면만)
"""
import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

NIH_BASE = "/kaggle/input/datasets/organizations/nih-chest-xrays/data"
CHX_BASE = "/kaggle/input/datasets/ashery/chexpert"


def find_base(base, marker, search_root="/kaggle/input"):
    """기본 경로에 marker 파일이 없으면 /kaggle/input 아래에서 찾는다 (Kaggle이 붙이는 경로가 바뀌어도 동작)."""
    if os.path.exists(os.path.join(base, marker)):
        return base
    hits = sorted(glob.glob(os.path.join(search_root, "**", marker), recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(f"{marker}를 찾지 못했습니다. 데이터셋을 input으로 붙였는지 확인하세요 (기본 경로: {base}).")
    found = os.path.dirname(hits[0])
    print(f"[path] {marker} → {found}", flush=True)
    return found


def nih_frames(base):
    base = find_base(base, "Data_Entry_2017.csv")
    df = pd.read_csv(os.path.join(base, "Data_Entry_2017.csv"))
    # images_001/images/*.png 이든 images_001/*.png 이든 찾음
    files = glob.glob(os.path.join(base, "images_*", "**", "*.png"), recursive=True)
    paths = {os.path.basename(p): p for p in files}
    df["Full_Path"] = df["Image Index"].map(paths)
    print(f"[nih] CSV {len(df)}장, PNG {len(paths)}개 찾음, 짝 없는 행 {df['Full_Path'].isna().sum()}개", flush=True)
    with open(os.path.join(base, "train_val_list.txt")) as f:
        train_list = set(line.strip() for line in f)
    is_train = df["Image Index"].isin(train_list)
    return {"nih_train": df[is_train], "nih_test": df[~is_train]}


def chexpert_frames(base):
    # valid.csv는 다른 데이터셋에도 있을 수 있어 CheXpert에만 있는 train/ 폴더와 함께 확인
    if not os.path.exists(os.path.join(base, "valid.csv")):
        hits = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/valid.csv", recursive=True)
                if os.path.isdir(os.path.join(os.path.dirname(p), "train"))
                and os.path.exists(os.path.join(os.path.dirname(p), "train.csv"))]
        if not hits:
            raise FileNotFoundError(f"CheXpert train.csv/valid.csv를 찾지 못했습니다 (기본 경로: {base}).")
        base = sorted(hits, key=len)[0]
        print(f"[path] CheXpert → {base}", flush=True)
    out = {}
    for name, csv in (("chexpert_train", "train.csv"), ("chexpert_valid", "valid.csv")):
        df = pd.read_csv(os.path.join(base, csv))
        rel = df["Path"].str.replace("CheXpert-v1.0-small/", "", regex=False).str.strip("/")
        df["Full_Path"] = [os.path.join(base, r) for r in rel]
        if not os.path.exists(df["Full_Path"].iloc[0]):
            raise FileNotFoundError(f"CheXpert 이미지 경로가 맞지 않습니다: {df['Full_Path'].iloc[0]}")
        # NIH는 정면만 있으므로 CheXpert도 정면만 (측면은 저장 공간만 차지)
        out[name] = df[df["Frontal/Lateral"] == "Frontal"]
    return out


def _load_one(job):
    path, size, mode = job
    try:
        img = Image.open(path).convert("L")
        if mode == "pad":
            img = ImageOps.pad(img, (size, size), method=Image.BILINEAR, color=0)
        else:
            img = img.resize((size, size), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)
    except Exception as e:  # 깨진 파일은 건너뛰고 기록
        return str(e)


def save_preview(arr, path, k=8):
    k = min(k, len(arr))
    if k:
        Image.fromarray(np.concatenate([arr[i] for i in range(k)], axis=1)).save(path)


def process(name, df, out, size, mode, workers):
    df = df[df["Full_Path"].notna()].reset_index(drop=True)
    n = len(df)
    stem = os.path.join(out, f"{name}_{size}")
    print(f"[{name}] {n}장 → {stem}.npy (약 {n * size * size / 1e9:.1f}GB)", flush=True)

    arr = np.lib.format.open_memmap(stem + ".npy.tmp", mode="w+", dtype=np.uint8, shape=(n, size, size))
    ok, failed, t0 = np.zeros(n, bool), [], time.time()
    jobs = [(p, size, mode) for p in df["Full_Path"]]
    with Pool(workers) as pool:
        for i, a in enumerate(pool.imap(_load_one, jobs, chunksize=32)):
            if isinstance(a, str):
                failed.append((df["Full_Path"][i], a))
            else:
                arr[i], ok[i] = a, True
            if (i + 1) % 5000 == 0 or i + 1 == n:
                sec = time.time() - t0
                print(f"  {i + 1}/{n}  {(i + 1) / sec:.0f}장/초  남은 시간 약 {(n - i - 1) * sec / (i + 1) / 60:.0f}분",
                      flush=True)
    arr.flush()
    save_preview(arr, os.path.join(out, f"preview_{name}.png"))
    del arr
    os.replace(stem + ".npy.tmp", stem + ".npy")

    df["row"] = np.arange(n)          # npy에서의 위치
    df = df[ok]                        # 읽기 실패한 사진은 CSV에서 뺌 (npy에는 빈 칸으로 남음)
    df.to_csv(stem + ".csv", index=False)
    print(f"[{name}] 완료 {len(df)}장, 실패 {len(failed)}장, {(time.time() - t0) / 60:.0f}분", flush=True)
    for p, e in failed[:5]:
        print(f"   실패 예: {p} ({e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+",
                    default=["chexpert_valid", "nih_test", "chexpert_train", "nih_train"],
                    choices=["nih_train", "nih_test", "chexpert_train", "chexpert_valid"])
    ap.add_argument("--nih-base", default=NIH_BASE)
    ap.add_argument("--chexpert-base", default=CHX_BASE)
    ap.add_argument("--out", default="/kaggle/working/xray224")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--resize", default="pad", choices=["pad", "stretch"])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="빠른 확인용: 세트마다 앞 N장만")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    frames = {}
    if any(s.startswith("nih") for s in args.sets):
        frames.update(nih_frames(args.nih_base))
    if any(s.startswith("chexpert") for s in args.sets):
        frames.update(chexpert_frames(args.chexpert_base))
    print(f"[config] size {args.size}, resize {args.resize}, workers {args.workers}", flush=True)
    for name in args.sets:
        df = frames[name].head(args.limit) if args.limit else frames[name]
        process(name, df, args.out, args.size, args.resize, args.workers)


if __name__ == "__main__":
    main()
