"""흉부 X-ray 웹 (FastAPI). 페이지 1개만 보여주고, 예측은 브라우저가 모델 서버(api/)를 직접 호출한다.
모델·데이터를 전혀 불러오지 않으므로 모델 서버와 따로 띄우고 따로 고칠 수 있다.

실행 (image/xray 폴더에서, 모델 서버를 먼저 띄운 뒤)
  python -m uvicorn web.app:app --port 8000
  → http://localhost:8000

환경 변수
  XRAY_API_URL  모델 서버 주소 (기본 http://localhost:8001)
"""
import json
import os

from fastapi import FastAPI
from fastapi.responses import FileResponse, Response

STATIC = os.path.join(os.path.dirname(__file__), "static")
API_URL = os.environ.get("XRAY_API_URL", "http://localhost:8001")

app = FastAPI(title="Chest X-ray Web")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/config.js")
def config():
    # 페이지가 어느 모델 서버를 부를지 여기서만 정한다 (배포 환경마다 바꾸기 쉽게)
    return Response(f"window.XRAY_API_URL = {json.dumps(API_URL)};", media_type="application/javascript")
