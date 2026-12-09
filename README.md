# 포트폴리오

## [`image/xray/`](image/xray/README.md) — 흉부 X-ray 판독 보조 AI

CheXpert로 학습하고 NIH로 테스트. CNN(ConvNeXt-T)과 ViT(ViT-S/16)를 같은 조건으로 비교해
성능이 비슷하고 더 빠른 ViT를 선택. FastAPI 모델 서버와 웹을 분리한 데모.

## [`drug-agent/`](drug-agent/PLAN.md) — 의약품 정보 상담 Agent (진행 중)

식약처 공개 의약품 정보로 만드는 RAG + Tool Calling Agent.
도구 선택은 작은 모델을 파인튜닝해 큰 모델과 품질·비용·속도를 비교한다.
