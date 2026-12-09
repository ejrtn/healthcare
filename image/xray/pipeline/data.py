"""NIH ChestX-ray14 / CheXpert 데이터 로딩 (preprocess.py가 만든 224 배열 파일에서 읽음).

두 데이터셋을 같은 형식의 DataFrame으로 만든다.
  - img_path : 원본 이미지 경로 (예측 CSV에서 사진을 구분하는 용도)
  - row      : 배열 파일(npy)에서 몇 번째 사진인지
  - patient  : 환자 ID (검증 분할을 환자 단위로 하기 위해)
  - 라벨 열   : 1.0(있음) / 0.0(없음) / NaN(모름 → 손실·평가에서 제외)

전처리 결과는 읽기만 하고 바꾸지 않는다.
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

NIH_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]

# CheXpert 원래 이름 → 이 프로젝트에서 쓰는 이름 (NIH와 같은 질병은 NIH 이름으로 맞춤)
CHEXPERT_RENAME = {"Pleural Effusion": "Effusion"}
CHEXPERT_LABELS = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Effusion", "Pleural Other", "Fracture", "Support Devices",
]

# 두 데이터셋에 모두 있는 질병 7개 → 교차 데이터셋 평가는 이 라벨만 본다
COMMON_LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Effusion", "Pneumonia", "Pneumothorax",
]

# preprocess.py 출력을 Kaggle 데이터셋(또는 노트북 출력)으로 붙인 경로
DEFAULT_ROOT = "/kaggle/input/datasets/yoodeoksu/x-ray-224/xray224"

# preprocess.py가 만든 세트 이름
#   nih_test       : NIH 공식 test (train_val_list.txt에 없는 이미지)
#   chexpert_valid : CheXpert 공식 valid (전문의 합의 라벨)
SETS = {
    ("nih", "train"): "nih_train",
    ("nih", "test"): "nih_test",
    ("chexpert", "train"): "chexpert_train",
    ("chexpert", "valid"): "chexpert_valid",
}


def _read(root, name, split, size):
    stem = os.path.join(root, f"{SETS[(name, split)]}_{size}")
    if not os.path.exists(stem + ".npy"):
        raise FileNotFoundError(
            f"전처리 파일이 없습니다: {stem}.npy\n"
            f"preprocess.py --size {size} 로 만들고 --data-root를 그 폴더로 주세요 (예: ls {root}).")
    df = pd.read_csv(stem + ".csv")
    df["img_path"] = df["Full_Path"]
    df["npy"] = stem + ".npy"   # 이 사진이 들어 있는 배열 파일
    return df


def load_nih(root, split, size=224):
    df = _read(root, "nih", split, size)
    findings = df["Finding Labels"].fillna("").str.split("|")
    for lbl in NIH_LABELS:
        # 부분 문자열이 아니라 '|'로 나눈 항목과 정확히 비교
        df[lbl] = findings.apply(lambda f, l=lbl: float(l in f))
    df["patient"] = "nih_" + df["Patient ID"].astype(str)
    return df, list(NIH_LABELS)


def load_chexpert(root, split, uncertain="ignore", size=224):
    """uncertain: CheXpert의 -1(불확실) 처리
         ignore → NaN (손실·평가에서 제외, 기본값)
         ones   → 1 (U-Ones)
         zeros  → 0 (U-Zeros)
    빈 칸(NaN)은 '언급 없음'이므로 0으로 본다 (CheXpert 논문 관례).
    """
    df = _read(root, "chexpert", split, size)
    df = df.rename(columns=CHEXPERT_RENAME)
    # NIH는 정면 사진만 있으므로 CheXpert도 정면만 쓴다 (preprocess.py에서 이미 걸렀지만 한 번 더 확인)
    df = df[df["Frontal/Lateral"] == "Frontal"].reset_index(drop=True)

    lab = df[CHEXPERT_LABELS].astype(float).fillna(0.0)
    if uncertain == "ignore":
        lab = lab.replace(-1.0, np.nan)
    elif uncertain == "ones":
        lab = lab.replace(-1.0, 1.0)
    elif uncertain == "zeros":
        lab = lab.replace(-1.0, 0.0)
    else:
        raise ValueError(uncertain)
    df[CHEXPERT_LABELS] = lab

    df["patient"] = "chx_" + df["Path"].str.extract(r"(patient\d+)", expand=False)
    return df, list(CHEXPERT_LABELS)


def load(name, root, split, uncertain="ignore", size=224):
    if name == "nih":
        return load_nih(root, split, size)
    if name == "chexpert":
        return load_chexpert(root, split, uncertain, size)
    raise ValueError(name)


def patient_split(df, val_frac=0.1, seed=42):
    """같은 환자의 사진이 학습과 검증에 나뉘어 들어가지 않게 환자 단위로 분할."""
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_idx, va_idx = next(gss.split(df, groups=df["patient"]))
    return df.iloc[tr_idx].reset_index(drop=True), df.iloc[va_idx].reset_index(drop=True)


_RAM = {}  # npy 경로 → 메모리에 올린 배열 (DataLoader worker는 fork로 복사 없이 공유)


def preload(npy):
    """배열 파일 전체를 메모리로 읽는다. 처음부터 끝까지 한 번에 읽어 빠르고,
    학습 중에는 디스크를 전혀 읽지 않는다 (섞인 순서로 디스크 여기저기를 읽는 것이 느린 문제 해결)."""
    if npy not in _RAM:
        t0 = time.time()
        _RAM[npy] = np.load(npy)
        a = _RAM[npy]
        print(f"[preload] {os.path.basename(npy)} {a.nbytes / 1e9:.1f}GB 메모리로 읽음 "
              f"({time.time() - t0:.0f}초)", flush=True)


class XrayDataset(Dataset):
    """배열 파일(npy)에서 사진을 꺼낸다. preload()로 메모리에 올렸으면 메모리에서,
    아니면 mmap으로 필요한 부분만 디스크에서 읽는다."""

    def __init__(self, df, labels, transform):
        self.npy = df["npy"].iloc[0]
        self.rows = df["row"].to_numpy()
        self.y = torch.tensor(df[labels].to_numpy(dtype=np.float32))  # NaN 포함 가능
        self.transform = transform
        self._arr = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self._arr is None:  # DataLoader worker마다 한 번 열기
            self._arr = _RAM.get(self.npy)
            if self._arr is None:
                self._arr = np.load(self.npy, mmap_mode="r")
        img = Image.fromarray(np.asarray(self._arr[self.rows[i]])).convert("RGB")
        return self.transform(img), self.y[i]
