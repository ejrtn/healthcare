"""'상위 %' 계산용 기준 확률.

모델 확률은 보정되지 않았으므로 숫자만 보면 높은지 낮은지 알기 어렵다.
같은 모델이 NIH test 2.6만 장에 낸 확률(평가 때 만든 preds_nih_test.csv)과 비교해
'이 확률이 그 사진들 중 상위 몇 %인가'를 알려준다.
"""
import os

import numpy as np
import pandas as pd


class Reference:
    def __init__(self, preds_csv, labels):
        self.path = preds_csv
        self.sorted_p = {}
        self.n = 0
        if not os.path.exists(preds_csv):
            print(f"[reference] {preds_csv} 없음 → 상위 % 없이 동작", flush=True)
            return
        df = pd.read_csv(preds_csv, usecols=[f"p_{l}" for l in labels])
        self.sorted_p = {l: np.sort(df[f"p_{l}"].to_numpy()) for l in labels}
        self.n = len(df)
        print(f"[reference] {os.path.basename(preds_csv)}: {self.n}장", flush=True)

    def percentile(self, label, p):
        if label not in self.sorted_p:
            return None
        s = self.sorted_p[label]
        # p 이상인 사진의 비율 → 가장 높은 확률이면 1/N
        return float(100 * (len(s) - np.searchsorted(s, p, side="left")) / len(s))
