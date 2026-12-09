# 포트폴리오

## [`image/xray/`](image/xray/README.md) — 흉부 X-ray 판독 보조 AI

CheXpert로 학습하고 NIH로 테스트. CNN(ConvNeXt-T)과 ViT(ViT-S/16)를 같은 조건으로 비교해
다른 병원에서 CNN이 조금 높고(+0.008, 기흉 +0.025), 질병마다 특정 위치의 작은 소견을 봐야 하는 특성에 맞아 CNN을 선택.
사전학습을 빼면 두 구조의 차이가 4.5배로 커지는 것도 확인. FastAPI 모델 서버와 웹을 분리한 데모.

## [`drug-agent/`](drug-agent/README.md) — 의약품 설명서 상담 Agent

식약처 설명서의 원문 문장만 골라 답하는 RAG + Tool Calling Agent. Qwen2.5-3B에 LoRA 두 개
(도구 고르기, 문장 번호 고르기)를 얹고, 나이 비교처럼 모델이 약한 부분은 코드 규칙으로 메웠다.
530문항 평가에서 처음부터 끝까지 recall 직접 .416 → .904, 간접 .206 → .743.
번호 고르기 vs 생성, rerank, 7B vs 학습 3B, 약 데이터 vs 약이 아닌 규정 문서 학습을 모두 같은 문항으로 비교해 정했다.
노트북 내장 GPU(llama.cpp)로 도는 FastAPI 데모 포함.
