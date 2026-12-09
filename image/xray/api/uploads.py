"""올린 사진 기록. 다시 열 때 모델을 또 돌리지 않도록 224 사진과 예측 결과를 같이 저장한다.

  uploads/<id>/image_224.png   224x224로 맞춘 흑백 사진 (모델이 실제로 본 사진)
  uploads/<id>/result.json     파일 이름·원본 크기·올린 시각·질병별 확률·Grad-CAM
원본 파일은 저장하지 않는다 (크기가 크고, 모델 입력은 224 사진이면 충분).
"""
import json
import os
import re
import shutil
import time
import uuid

import numpy as np
from PIL import Image

ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


class UploadStore:
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _dir(self, uid):
        if not ID_RE.match(uid):
            raise KeyError(uid)
        d = os.path.join(self.root, uid)
        if not os.path.isdir(d):
            raise KeyError(uid)
        return d

    def save(self, gray, record):
        uid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        d = os.path.join(self.root, uid)
        os.makedirs(d)
        Image.fromarray(gray).save(os.path.join(d, "image_224.png"))
        record = {"id": uid, "created": time.strftime("%Y-%m-%d %H:%M:%S"), **record}
        with open(os.path.join(d, "result.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False)
        return record

    def load(self, uid):
        d = self._dir(uid)
        with open(os.path.join(d, "result.json"), encoding="utf-8") as f:
            record = json.load(f)
        gray = np.asarray(Image.open(os.path.join(d, "image_224.png")).convert("L"))
        return record, gray

    def list(self):
        out = []
        for uid in sorted(os.listdir(self.root), reverse=True):  # 최근 것부터
            if not ID_RE.match(uid):
                continue
            try:
                with open(os.path.join(self.root, uid, "result.json"), encoding="utf-8") as f:
                    r = json.load(f)
            except (OSError, ValueError):
                continue
            top = max(r["preds"], key=lambda x: x["p"])
            out.append({"id": uid, "created": r["created"], "meta": r["meta"],
                        "top": {"label": top["label"], "p": top["p"], "top_pct": top["top_pct"]}})
        return out

    def delete(self, uid):
        shutil.rmtree(self._dir(uid))
