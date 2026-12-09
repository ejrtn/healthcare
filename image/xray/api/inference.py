"""모델 로드와 예측 + Grad-CAM. 웹과 무관한 순수 추론 부분.

입력은 흑백 사진 한 장(2차원 uint8 배열). 올린 사진은 크기가 제각각이므로
resize_to_224로 학습 때와 똑같이 224x224로 맞춘다 (pipeline/preprocess.py의 pad:
비율을 유지한 채 긴 변을 224로 줄이고, 남는 곳은 검은색으로 채움). 이미 224x224면 그대로 쓴다.
"""
import os
import sys
import threading

import numpy as np
import torch
from PIL import Image, ImageOps

PIPELINE = os.path.join(os.path.dirname(__file__), "..", "pipeline")
sys.path.insert(0, os.path.abspath(PIPELINE))
from errors import cam_layer  # noqa: E402  (ConvNeXt/ViT 둘 다 지원하는 Grad-CAM 층 선택)
from models import build_model, build_transforms  # noqa: E402


def to_gray(img):
    """PIL 이미지 또는 numpy 배열 → 흑백 PIL 이미지 (크기는 그대로)."""
    if isinstance(img, np.ndarray):
        a = np.asarray(img)
        if a.ndim == 3 and a.shape[-1] in (3, 4):      # (H, W, C) 컬러
            a = a[..., :3].mean(-1)
        if a.ndim != 2:
            raise ValueError(f"사진 한 장은 2차원 배열이어야 합니다 (받은 모양 {a.shape})")
        if a.dtype != np.uint8:                         # 16비트 DICOM 변환본 등 → 0~255로
            a = a.astype(np.float32)
            lo, hi = float(a.min()), float(a.max())
            a = ((a - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
        img = Image.fromarray(a)
    return img.convert("L")


def resize_to_224(img, size=224):
    """올린 사진 → (size, size) uint8 흑백 + 원본 크기 (가로, 세로).

    학습 데이터(preprocess.py --resize pad)와 같은 방법: 비율 유지 + 검은 여백.
    늘려서 맞추면(stretch) 심장·폐 모양이 바뀌어 학습 때와 다른 사진이 된다.
    """
    img = to_gray(img)
    original = img.size
    if img.size != (size, size):
        img = ImageOps.pad(img, (size, size), method=Image.BILINEAR, color=0)
    return np.asarray(img, dtype=np.uint8), original


class XrayModel:
    def __init__(self, ckpt_path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.name = ck["model"]
        self.labels = list(ck["labels"])
        self.img_size = ck["img_size"]
        self.best_epoch = ck.get("epoch")
        self.val_auc = ck.get("val_mean_auc")
        model, _ = build_model(self.name, len(self.labels), self.img_size, pretrained=False)
        model.load_state_dict(ck["state_dict"])
        self.model = model.to(self.device).eval()
        self.tf = build_transforms(self.model, self.img_size, train=False)
        self._lock = threading.Lock()  # 요청이 동시에 와도 기울기 계산이 섞이지 않게

    def predict(self, gray):
        """gray: (224, 224) uint8 → (확률 (L,), Grad-CAM (L, h, w) 0~1)."""
        x = self.tf(Image.fromarray(gray).convert("RGB")).unsqueeze(0).to(self.device)
        layer, to_map = cam_layer(self.model)
        store = {}
        with self._lock:
            h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
            try:
                logits = self.model(x)[0]
                act = store["a"]
                grads = [torch.autograd.grad(logits[j], act, retain_graph=j < len(self.labels) - 1)[0]
                         for j in range(len(self.labels))]
            finally:
                h.remove()
        a = to_map(act.detach())[0]                          # (C, h, w)
        cams = []
        for g in grads:
            g = to_map(g)[0]
            cam = torch.relu((g.mean(dim=(1, 2), keepdim=True) * a).sum(0))
            cams.append((cam / cam.max().clamp(min=1e-8)).cpu().numpy())
        probs = torch.sigmoid(logits.detach()).cpu().numpy()
        return probs, np.stack(cams)
