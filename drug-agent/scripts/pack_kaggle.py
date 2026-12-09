"""Kaggle 입력 묶음 만들기 → data/kaggle/drug_agent_bundle.zip (이 파일 하나만 Kaggle 데이터셋에 올린다)

Agent 루프는 LLM 호출 사이에 도구(설명서 검색, DUR)를 실행해야 하므로 코드와 데이터를 함께 올린다.
  src/*.py                                  도구·Agent 코드
  data/processed/chunks.jsonl               설명서 조각
  data/raw/{easy,dur_list,ingr_combo}/      DUR·제품 원본 (도구가 읽음)
  data/eval/router_v1.jsonl                 Agent 평가 질문
  data/kaggle/answer_input/prompts.jsonl    고정 검색 + 답변 프롬프트 (기존 답변 평가)
  data/eval/answer_v1.jsonl                 답변 모델 평가 (도구 결과 고정)
  data/train/{router,answer}_sft_v1/        학습 데이터
  data/eval/e2e_v1.jsonl                    처음부터 끝까지 평가 (kaggle/e2e_gen.py)
  models/router_lora_v1/                    라우터 LoRA 어댑터 (e2e 평가에서 vLLM에 얹어 씀, 약 120MB)
  data/kaggle/e2e_run1/                     e2e 1차 실행의 3B 라우터 결과·A 답변 (e2e_base2에서 다시 계산하지 않고 씀)
  data/kaggle/e2e_run2/e2e_route_3brouter   라우터 어댑터의 도구 결과 (select_* 평가에서 씀)
  kaggle/*.py                               Kaggle에서 !python으로 실행할 스크립트 (answer_gen, train_lora, run_experiment)

  python scripts/export_prompts.py   # prompts.jsonl 먼저
  python scripts/pack_kaggle.py
"""
import glob
import os
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from datago import ROOT  # noqa: E402

OUT = os.path.join(ROOT, "data", "kaggle", "drug_agent_bundle.zip")
FILES = (["src/*.py", "kaggle/*.py", "data/processed/chunks.jsonl", "data/eval/router_v1.jsonl",
          "data/kaggle/answer_input/prompts.jsonl", "data/eval/answer_v1.jsonl", "data/eval/e2e_v1.jsonl",
          "data/train/*/*.jsonl", "models/router_lora_v1/adapter_config.json",
          "models/router_lora_v1/adapter_model.safetensors",
          "data/kaggle/e2e_run1/e2e_route_3b.jsonl", "data/kaggle/e2e_run1/e2e_ans_3b_*.jsonl",
          "data/kaggle/e2e_run1/e2e_meta_route_3b_route.json", "data/kaggle/e2e_run2/e2e_route_3brouter.jsonl"]
         + [f"data/raw/{n}/*.json" for n in ("easy", "dur_list", "ingr_combo")])


def main():
    paths = sorted({p for pat in FILES for p in glob.glob(os.path.join(ROOT, pat))})
    assert any(p.endswith("prompts.jsonl") for p in paths), "prompts.jsonl이 없습니다. export_prompts.py를 먼저 실행하세요"
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, os.path.join("drug-agent", os.path.relpath(p, ROOT)))
    print(f"{len(paths)}개 파일 → {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
