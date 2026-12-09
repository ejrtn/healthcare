"""AUROC 계산 (NaN 라벨 제외)과 bootstrap 신뢰구간."""
import numpy as np
from sklearn.metrics import roc_auc_score


def label_auc(y, p):
    """y에 NaN이 있으면 그 샘플은 뺀다. 양성·음성 중 하나가 없으면 None."""
    m = ~np.isnan(y)
    y, p = y[m], p[m]
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def per_label_auc(Y, P, labels):
    return {lbl: label_auc(Y[:, i], P[:, i]) for i, lbl in enumerate(labels)}


def mean_auc(aucs):
    vals = [v for v in aucs.values() if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_ci(Y, P, labels, n_boot=1000, seed=0, groups=None):
    """라벨별 AUC와 평균 AUC의 95% 구간.

    groups(환자 ID)를 주면 환자 단위로 다시 뽑는다
    (한 환자의 여러 사진이 서로 비슷해서 이미지 단위로 뽑으면 구간이 너무 좁아짐).
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(Y))
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]

    boot = {lbl: [] for lbl in labels}
    boot_mean = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        aucs = per_label_auc(Y[idx], P[idx], labels)
        for lbl, v in aucs.items():
            if v is not None:
                boot[lbl].append(v)
        boot_mean.append(mean_auc(aucs))

    def ci(xs):
        return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))] if xs else None

    return {lbl: ci(v) for lbl, v in boot.items()}, ci(boot_mean)
