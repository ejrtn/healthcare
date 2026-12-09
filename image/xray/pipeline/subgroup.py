"""NIH test 예측을 촬영 방식(AP/PA)·성별·나이로 나눠 본다 (지름길 학습 점검). GPU 불필요.

질문
  1. 그룹마다 AUROC가 얼마나 다른가? (특정 그룹에서만 잘 맞히면 그 그룹의 특징에 기대고 있을 수 있음)
  2. 질병이 '없는' 사진만 놓고, AP(누워서·이동식 촬영) 사진에 더 높은 확률을 주는가?
     → 그렇다면 병변이 아니라 '누워서 찍은 사진 = 아픈 환자'라는 단서를 쓰고 있다는 신호.
     view_auc: 음성 사진에서 예측 확률로 AP와 PA를 가르는 AUROC (0.5 = 촬영 방식을 안 봄, 1 = 강하게 봄)

  python subgroup.py --meta Data_Entry_2017.csv \
      results/chexpert_convnext_tiny_f1_s42 results/chexpert_vit_small_f1_s42 ...

--meta: NIH의 Data_Entry_2017.csv 또는 preprocess.py가 만든 nih_test_224.csv (둘 다 Image Index, View Position,
        Patient Gender, Patient Age 열이 있음)
결과: 화면 출력 + results/subgroup_nih_test.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import COMMON_LABELS


def auc(y, p):
    ok = ~np.isnan(y)
    y, p = y[ok], p[ok]
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, p)


def mean_auc(df, labels):
    return np.nanmean([auc(df[f"y_{l}"].to_numpy(), df[f"p_{l}"].to_numpy()) for l in labels])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="preds_nih_test.csv가 있는 결과 폴더들")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="results/subgroup_nih_test.csv")
    args = ap.parse_args()

    meta = pd.read_csv(args.meta)[["Image Index", "View Position", "Patient Gender", "Patient Age"]]
    meta["age"] = pd.cut(meta["Patient Age"], [0, 40, 60, 200], right=False,
                         labels=["<40", "40-59", "60+"])

    rows = []
    for run in args.runs:
        name = os.path.basename(run.rstrip("/\\"))
        df = pd.read_csv(os.path.join(run, "preds_nih_test.csv"))
        df["Image Index"] = df["img_path"].map(os.path.basename)
        df = df.merge(meta, on="Image Index", how="left", validate="one_to_one")
        assert df["View Position"].notna().all(), "메타데이터와 짝이 안 맞는 사진이 있음"
        labels = [l for l in COMMON_LABELS if f"p_{l}" in df]

        r = {"run": name, "all": mean_auc(df, labels), "n": len(df)}
        for col, key in (("View Position", "view"), ("Patient Gender", "sex"), ("age", "age")):
            for g, sub in df.groupby(col, observed=True):
                r[f"{key}={g}"] = mean_auc(sub, labels)
                r[f"n_{key}={g}"] = len(sub)

        # 음성 사진에서 AP/PA를 예측 확률로 가를 수 있는가 (질병별)
        is_ap = (df["View Position"] == "AP").astype(float).to_numpy()
        for l in labels:
            neg = (df[f"y_{l}"] == 0).to_numpy()
            r[f"view_auc_{l}"] = auc(is_ap[neg], df.loc[neg, f"p_{l}"].to_numpy())
        r["view_auc_mean"] = np.nanmean([r[f"view_auc_{l}"] for l in labels])
        rows.append(r)

    res = pd.DataFrame(rows).set_index("run")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    res.to_csv(args.out)

    # 그룹 크기와 그룹별 양성 비율 (점수 차이가 '양성이 많아서'인지 구분용)
    g0 = df  # 마지막 run 기준이지만 라벨·메타는 모든 run이 같음
    print("[그룹 크기와 양성 비율]")
    for col in ("View Position", "Patient Gender", "age"):
        t = g0.groupby(col, observed=True)[[f"y_{l}" for l in labels]].mean().round(3)
        t.insert(0, "n", g0.groupby(col, observed=True).size())
        t.columns = ["n"] + labels
        print(t.to_string(), "\n")

    pd.set_option("display.width", 200)
    cols = ["all"] + [c for c in res.columns if c.split("=")[0] in ("view", "sex", "age")]
    print("[공통 7개 평균 AUROC, 그룹별]")
    print(res[cols].round(4).to_string(), "\n")
    print("[음성 사진에서 촬영 방식(AP vs PA)을 가르는 AUROC — 0.5면 촬영 방식을 안 봄]")
    print(res[[c for c in res.columns if c.startswith("view_auc")]].round(3)
          .rename(columns=lambda c: c.replace("view_auc_", "")).to_string())
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
