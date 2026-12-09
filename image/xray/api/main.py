"""흉부 X-ray 모델 서버 (FastAPI). 화면 없이 JSON만 준다 — 화면은 web/이 따로 맡는다.

모델: CheXpert로 학습한 ConvNeXt-T (ImageNet 사전학습 → 전체 미세조정), 공통 7개 질병.
기흉(폐 가장자리의 얇은 선)처럼 특정 위치의 작은 소견을 봐야 하는 질병이 있어, 가까운 영역을 촘촘히 보는
CNN을 쓴다. 다른 병원(NIH) test에서도 ViT보다 높았다 (평균 AUROC +0.008, 기흉 +0.025).
연구·포트폴리오용 데모이며 진단에 쓰면 안 된다.

실행 (image/xray 폴더에서)
  python -m uvicorn api.main:app --port 8001

환경 변수 (모두 선택)
  XRAY_CKPT        모델 파일             기본 checkpoints/chexpert_convnext_tiny_f1_s42/best.pt
  XRAY_REF_PREDS   '상위 %' 기준 예측    기본 results/chexpert_convnext_tiny_f1_s42/preds_nih_test.csv
  XRAY_UPLOAD_DIR  올린 사진 기록 폴더   기본 uploads
  XRAY_WEB_ORIGIN  웹 주소(CORS)         기본 http://localhost:8000

API
  GET    /health
  GET    /info            모델·라벨
  POST   /predict         업로드 예측 (image: png/jpg/npy, index: npy가 여러 장일 때) → 기록에 저장
  GET    /uploads         올린 기록 목록 (최근 것부터)
  GET    /uploads/{id}    기록 다시 보기 (저장된 결과, 모델을 다시 돌리지 않음)
  DELETE /uploads/{id}    기록 지우기
"""
import base64
import io
import os
import sys

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from .inference import XrayModel, resize_to_224  # noqa: E402
from .reference import Reference  # noqa: E402
from .uploads import UploadStore  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CKPT = os.environ.get("XRAY_CKPT", os.path.join(ROOT, "checkpoints", "chexpert_convnext_tiny_f1_s42", "best.pt"))
REF_PREDS = os.environ.get("XRAY_REF_PREDS",
                           os.path.join(ROOT, "results", "chexpert_convnext_tiny_f1_s42", "preds_nih_test.csv"))
UPLOAD_DIR = os.environ.get("XRAY_UPLOAD_DIR", os.path.join(ROOT, "uploads"))
WEB_ORIGIN = os.environ.get("XRAY_WEB_ORIGIN", "http://localhost:8000")
MAX_UPLOAD = 300 * 1024 * 1024  # 300MB (npy 여러 장 묶음까지)

if not os.path.exists(CKPT):
    raise SystemExit(f"모델 파일이 없습니다: {CKPT} (XRAY_CKPT로 경로를 지정하세요)")
MODEL = XrayModel(CKPT)
print(f"[model] {MODEL.name} ({MODEL.device}), best epoch {MODEL.best_epoch}, 라벨 {MODEL.labels}", flush=True)
REF = Reference(REF_PREDS, MODEL.labels)
STORE = UploadStore(UPLOAD_DIR)

app = FastAPI(title="Chest X-ray CNN API")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in WEB_ORIGIN.split(",")],
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])


def png_b64(gray):
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def with_image(record, gray):
    return {**record, "image_png": png_b64(gray)}


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/info")
def info():
    return {"model": MODEL.name, "best_epoch": MODEL.best_epoch, "val_mean_auc": MODEL.val_auc,
            "labels": MODEL.labels, "device": str(MODEL.device), "reference_n": REF.n}


def read_upload(raw, fname, index):
    """업로드 파일 → (사진 한 장, 묶음 안 사진 수). npy는 (H, W), (H, W, 3|4), (N, H, W)."""
    if fname.endswith(".npy"):
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        if arr.ndim == 3 and arr.shape[-1] not in (3, 4):   # (N, H, W) 여러 장
            n = arr.shape[0]
            if not 0 <= index < n:
                raise HTTPException(400, f"이 npy에는 {n}장이 있습니다. 번호는 0~{n - 1} 사이여야 합니다")
            return arr[index], n
        return arr, 1
    return Image.open(io.BytesIO(raw)), 1


@app.post("/predict")
async def predict_upload(image: UploadFile = File(...), index: int = Form(0)):
    raw = await image.read()
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "파일이 너무 큽니다 (300MB 이하)")
    try:
        img, n = read_upload(raw, (image.filename or "").lower(), index)
        gray, (w, h) = resize_to_224(img)        # 크기가 제각각인 사진을 학습 때처럼 224x224로
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"사진을 읽지 못했습니다: {e}")
    probs, cams = MODEL.predict(gray)
    preds = [{"label": l, "p": float(probs[j]), "top_pct": REF.percentile(l, float(probs[j])),
              "cam": np.round(cams[j], 3).tolist()} for j, l in enumerate(MODEL.labels)]
    meta = {"upload": image.filename, "index": index if n > 1 else None, "n_images": n,
            "original_size": [w, h], "resized": [int(gray.shape[1]), int(gray.shape[0])]}
    record = STORE.save(gray, {"meta": meta, "preds": preds})
    return with_image(record, gray)


@app.get("/uploads")
def list_uploads():
    return {"items": STORE.list()}


@app.get("/uploads/{uid}")
def get_upload(uid: str):
    try:
        record, gray = STORE.load(uid)
    except KeyError:
        raise HTTPException(404, "기록이 없습니다")
    return with_image(record, gray)


@app.delete("/uploads/{uid}")
def delete_upload(uid: str):
    try:
        STORE.delete(uid)
    except KeyError:
        raise HTTPException(404, "기록이 없습니다")
    return {"ok": True}
