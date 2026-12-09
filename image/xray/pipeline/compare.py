"""두 모델의 차이가 우연인지 확인 (paired bootstrap).

같은 test 세트의 preds_<세트>.csv 두 개를 받아, 같은 환자 묶음을 다시 뽑을 때마다
두 모델의 공통 라벨 평균 AUC 차이(B - A)를 계산하고 95% 구간을 낸다.
구간이 0을 포함하지 않으면 차이가 있다고 본다.

  python compare.py runs/chexpert_convnext_tiny_f1_s42/preds_nih_test.csv \
                    runs/chexpert_vit_small_f1_s42/preds_nih_test.csv
"""
import argparse

import numpy as np
import pandas as pd

from data import COMMON_LABELS
from metrics import mean_auc, per_label_auc


def load(path):
    df = pd.read_csv(path)
    labels = [c[2:] for c in df.columns if c.startswith("p_")]
    return df, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--labels", default="common", choices=["common", "all"])
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    a, la = load(args.a)
    b, lb = load(args.b)
    if not a["img_path"].equals(b["img_path"]):
        raise SystemExit("두 파일의 이미지 순서가 다릅니다 (같은 test 세트인지 확인).")
    labels = [l for l in la if l in lb]
    if args.labels == "common":
        labels = [l for l in labels if l in COMMON_LABELS]

    Y = a[[f"y_{l}" for l in labels]].to_numpy()
    PA = a[[f"p_{l}" for l in labels]].to_numpy()
    PB = b[[f"p_{l}" for l in labels]].to_numpy()

    aa, ab = per_label_auc(Y, PA, labels), per_label_auc(Y, PB, labels)
    print(f"{'label':<14} {'A':>7} {'B':>7} {'B-A':>7}")
    for l in labels:
        if aa[l] is not None and ab[l] is not None:
            print(f"{l:<14} {aa[l]:7.4f} {ab[l]:7.4f} {ab[l] - aa[l]:+7.4f}")
    diff = mean_auc(ab) - mean_auc(aa)

    rng = np.random.default_rng(0)
    uniq, inv = np.unique(a["patient"].to_numpy(), return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    ds = []
    for _ in range(args.n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        ds.append(mean_auc(per_label_auc(Y[idx], PB[idx], labels))
                  - mean_auc(per_label_auc(Y[idx], PA[idx], labels)))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    print(f"\n평균 AUC  A {mean_auc(aa):.4f}  B {mean_auc(ab):.4f}")
    print(f"차이 B-A {diff:+.4f}  95% 구간 [{lo:+.4f}, {hi:+.4f}]"
          f"  → {'유의함' if lo > 0 or hi < 0 else '0을 포함 (차이 불확실)'}")


if __name__ == "__main__":
    main()
