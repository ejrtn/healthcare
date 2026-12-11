"""seed 반복 결과 정리: CNN vs ViT 차이가 학습 seed를 바꿔도 유지되는가.

runs 폴더 아래 chexpert_<모델>_f1_s<seed>/preds_<세트>.csv 를 읽어
  1) seed마다 CNN, ViT 평균 AUROC와 차이(ViT − CNN), 환자 단위 paired bootstrap 95% 구간
  2) seed 사이 흔들림: 모델별 평균 AUROC의 평균·표준편차, 차이의 평균·표준편차·최소·최대, 부호가 모두 같은지
  3) seed 평균 예측(세 seed의 확률 평균)끼리의 차이와 구간 — seed 흔들림을 줄인 비교
  4) 질병별 차이의 seed 평균과, 질병마다 몇 개 seed에서 CNN이 높은지

  python pipeline/seeds.py --runs results --seeds 42 43 44 [--set nih_test]
결과: 화면 출력 + <runs>/seeds_<세트>.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from data import COMMON_LABELS
from metrics import mean_auc, per_label_auc

MODELS = {"CNN": "convnext_tiny", "ViT": "vit_small"}


def load(runs, model, seed, set_name):
    df = pd.read_csv(os.path.join(runs, f"chexpert_{model}_f1_s{seed}", f"preds_{set_name}.csv"))
    labels = [c[2:] for c in df.columns if c.startswith("p_") and c[2:] in COMMON_LABELS]
    return df, labels


def paired(df, Y, PA, PB, labels, n_boot, rng_seed=0):
    """B − A 평균 AUROC 차이와 환자 단위 paired bootstrap 95% 구간"""
    d = mean_auc(per_label_auc(Y, PB, labels)) - mean_auc(per_label_auc(Y, PA, labels))
    rng = np.random.default_rng(rng_seed)
    uniq, inv = np.unique(df["patient"].to_numpy(), return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    ds = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        ds.append(mean_auc(per_label_auc(Y[idx], PB[idx], labels)) - mean_auc(per_label_auc(Y[idx], PA[idx], labels)))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return d, float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--set", default="nih_test")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    base, labels = load(args.runs, MODELS["CNN"], args.seeds[0], args.set)
    Y = base[[f"y_{l}" for l in labels]].to_numpy()
    P = {}
    for name, model in MODELS.items():
        for s in args.seeds:
            df, _ = load(args.runs, model, s, args.set)
            if not df["img_path"].equals(base["img_path"]):
                raise SystemExit(f"이미지 순서가 다릅니다: {model} s{s}")
            P[name, s] = df[[f"p_{l}" for l in labels]].to_numpy()

    out = {"set": args.set, "seeds": args.seeds, "n_images": len(base), "per_seed": [], "per_label": {}}
    print(f"[{args.set}] {len(base)}장, 질병 {len(labels)}개, seed {args.seeds}\n")
    print(f"{'seed':>5} {'CNN':>7} {'ViT':>7} {'ViT−CNN':>8}  95% 구간")
    for s in args.seeds:
        a = mean_auc(per_label_auc(Y, P["CNN", s], labels))
        b = mean_auc(per_label_auc(Y, P["ViT", s], labels))
        d, lo, hi = paired(base, Y, P["CNN", s], P["ViT", s], labels, args.n_boot)
        out["per_seed"].append({"seed": s, "cnn": a, "vit": b, "diff": d, "lo": lo, "hi": hi})
        print(f"{s:>5} {a:7.4f} {b:7.4f} {d:+8.4f}  [{lo:+.4f}, {hi:+.4f}]")

    cnn = np.array([r["cnn"] for r in out["per_seed"]])
    vit = np.array([r["vit"] for r in out["per_seed"]])
    diff = vit - cnn
    out["across_seeds"] = {
        "cnn_mean": float(cnn.mean()), "cnn_sd": float(cnn.std(ddof=1)),
        "vit_mean": float(vit.mean()), "vit_sd": float(vit.std(ddof=1)),
        "diff_mean": float(diff.mean()), "diff_sd": float(diff.std(ddof=1)),
        "diff_min": float(diff.min()), "diff_max": float(diff.max()),
        "same_sign": bool((diff < 0).all() or (diff > 0).all()),
        "ci_excludes_0": int(sum(1 for r in out["per_seed"] if r["lo"] > 0 or r["hi"] < 0)),
    }
    x = out["across_seeds"]
    print(f"\nseed {len(args.seeds)}개: CNN {x['cnn_mean']:.4f} ± {x['cnn_sd']:.4f}, ViT {x['vit_mean']:.4f} ± {x['vit_sd']:.4f}")
    print(f"차이 평균 {x['diff_mean']:+.4f} ± {x['diff_sd']:.4f} (최소 {x['diff_min']:+.4f}, 최대 {x['diff_max']:+.4f}), "
          f"부호 모두 같음: {x['same_sign']}, 구간이 0을 넘는 seed {x['ci_excludes_0']}/{len(args.seeds)}")

    ens_a = np.mean([P["CNN", s] for s in args.seeds], axis=0)
    ens_b = np.mean([P["ViT", s] for s in args.seeds], axis=0)
    d, lo, hi = paired(base, Y, ens_a, ens_b, labels, args.n_boot)
    out["seed_mean_pred"] = {"cnn": mean_auc(per_label_auc(Y, ens_a, labels)), "vit": mean_auc(per_label_auc(Y, ens_b, labels)),
                             "diff": d, "lo": lo, "hi": hi}
    print(f"seed 평균 예측끼리: ViT − CNN {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    print(f"\n{'질병':<14} {'차이 평균':>9} {'CNN 높은 seed':>13}")
    for i, l in enumerate(labels):
        ds = []
        for s in args.seeds:
            aa = per_label_auc(Y[:, [i]], P["CNN", s][:, [i]], [l])[l]
            bb = per_label_auc(Y[:, [i]], P["ViT", s][:, [i]], [l])[l]
            ds.append(bb - aa)
        out["per_label"][l] = {"diff_mean": float(np.mean(ds)), "cnn_higher": int(sum(v < 0 for v in ds)), "diffs": ds}
        print(f"{l:<14} {np.mean(ds):+9.4f} {sum(v < 0 for v in ds):>9}/{len(ds)}")

    path = os.path.join(args.runs, f"seeds_{args.set}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n→ {path}")


if __name__ == "__main__":
    main()
