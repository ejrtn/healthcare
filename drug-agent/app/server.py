"""웹으로 확인하기: FastAPI + 한 장짜리 화면.

처음 한 번 준비 (models/ 아래, git에 안 올라감)
  models/llama_cpp/bin_vulkan/, bin_cpu/  llama.cpp b13083 Windows 실행 파일 (Vulkan이 있으면 내장 GPU, 없으면 CPU)
  models/llama_cpp/src/                 같은 버전 소스 (GGUF 변환 스크립트)
  models/gguf/                          아래 변환 결과
    python models\\llama_cpp\\src\\convert_hf_to_gguf.py <Qwen2.5-3B-Instruct 폴더> --outtype q8_0 --outfile models\\gguf\\qwen2.5-3b-instruct-q8_0.gguf
    python models\\llama_cpp\\src\\convert_lora_to_gguf.py models\\router_lora_v1 --base <같은 폴더> --outtype f16 --outfile models\\gguf\\router_lora_v1.gguf
    python models\\llama_cpp\\src\\convert_lora_to_gguf.py models\\select_DG_lora_v1 --base <같은 폴더> --outtype f16 --outfile models\\gguf\\select_DG_lora_v1.gguf

실행 (drug-agent 폴더에서):
  .venv\\Scripts\\python.exe -m uvicorn app.server:app --port 8000
  → http://127.0.0.1:8000

서버가 뜨면 뒤에서 llama-server(포트 8081)를 띄운다. 화면 위쪽에 모델 상태가 보인다.
API
  GET  /api/status    모델 상태
  GET  /api/examples  평가 질문 530개 (qid, 직접/간접, 유형, dev/test)
  POST /api/ask       {question, router_lora, select_lora, age_rule, conversation, context} → 단계별 결과
                      context: 직전 응답의 conversation.context를 그대로 → 이어지는 대화
                      되물으면 conversation.clarify.options[].question 중 하나를 같은 context로 다시 보낸다
                      이전 대화 없이 평가 질문과 글자까지 같으면 정답과 비교한 점수도 준다
"""
import json
import os
import sys
import threading
from contextlib import asynccontextmanager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from service import Pipeline  # noqa: E402

pipe = Pipeline()


@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=pipe.load, daemon=True).start()  # 모델 서버는 뒤에서 띄운다
    yield
    pipe.close()


app = FastAPI(title="drug-agent", lifespan=lifespan)

with open(os.path.join(ROOT, "data", "eval", "e2e_v1.jsonl"), encoding="utf-8") as f:
    EVAL = [json.loads(line) for line in f]
BY_TEXT = {q["question"].strip(): q for q in EVAL}


class Turn(BaseModel):
    """이전 턴 하나 (서버가 직전 응답의 conversation.context로 준 것을 화면이 그대로 돌려보냄)"""
    q: str = Field(max_length=400)
    calls: list[dict] = Field(default_factory=list, max_length=4)
    results: list[dict] = Field(default_factory=list, max_length=4)


class Pending(BaseModel):
    """직전 응답이 되물은 것 (conversation.clarify.pending을 그대로 돌려보냄). 이번 입력을 그 답으로 본다"""
    question: str = Field(max_length=400)
    input: str = Field(max_length=100)
    asks: int = Field(default=1, ge=1, le=10)


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=300)
    router_lora: bool = True
    select_lora: bool = True
    age_rule: bool = True
    conversation: bool = True       # 이어지는 대화 + 되묻기·다시 찾기 규칙. 끄면 평가와 같은 질문 하나짜리
    context: list[Turn] = Field(default_factory=list, max_length=4)
    pending: Pending | None = None   # 되묻기에 대한 답일 때만 (약 이름을 다시 쓰거나 '모르겠어')


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "app", "static", "index.html"))


@app.get("/api/status")
def status():
    return pipe.status


@app.get("/api/examples")
def examples():
    return [{k: q[k] for k in ("qid", "variant", "type", "split", "category", "question")} for q in EVAL]


@app.post("/api/ask")
def ask(req: Ask):  # def(동기) → FastAPI가 스레드에서 돌려 서버가 멈추지 않음
    if pipe.status["state"] != "ready":
        raise HTTPException(503, f"모델 상태: {pipe.status['state']} {pipe.status.get('error') or ''}")
    q = req.question.strip()
    ctx = [t.model_dump() for t in req.context] if req.conversation else []
    if len(json.dumps(ctx, ensure_ascii=False)) > 8000:
        raise HTTPException(413, "이전 대화가 너무 깁니다. 대화를 새로 시작하세요.")
    gold = None if ctx else BY_TEXT.get(q)  # 정답 비교는 첫 질문(이전 대화 없음)일 때만
    return pipe.ask(q, req.router_lora, req.select_lora, req.age_rule, gold=gold, context=ctx, conversation=req.conversation,
                    pending=req.pending.model_dump() if req.pending else None)
