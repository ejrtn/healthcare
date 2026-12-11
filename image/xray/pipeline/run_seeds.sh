#!/bin/bash
# seed 반복: 사전학습 CNN(ConvNeXt-T)과 ViT(ViT-S/16)를 seed 43, 44로 다시 학습하고 평가한다 (Kaggle T4×2, 세션 하나).
# GPU 0은 CNN, GPU 1은 ViT를 동시에 돌린다. 검증 분할은 seed 42와 같게 고정(--split-seed 42) → 학습 무작위성만 바뀐다.
# 두 학습이 같은 배열 파일을 쓰므로 메모리에 따로 올리지 않고(--no-preload) OS 캐시를 함께 쓴다 (9.6GB × 2 → 1번).
#
#   CODE=/kaggle/input/datasets/yoodeoksu/python-code
#   bash $CODE/run_seeds.sh
#
# 결과: /kaggle/working/xray_runs/chexpert_<모델>_f1_s<seed>/ (preds_nih_test.csv, preds_chexpert_valid.csv, 로그)
# 평가가 끝난 실행은 last.pt(이어 학습용)를 지운다. best.pt는 남긴다.
CODE=$(cd "$(dirname "$0")" && pwd)
R=/kaggle/working/xray_runs
SEEDS="${SEEDS:-43 44}"
mkdir -p $R

run() {
  gpu=$1; model=$2
  for s in $SEEDS; do
    name=chexpert_${model}_f1_s$s
    echo "[$(date +%H:%M)] GPU$gpu $name 학습 시작"
    CUDA_VISIBLE_DEVICES=$gpu python -u $CODE/train.py --model $model --seed $s --split-seed 42 \
      --no-preload --workers 2 --out-dir $R > $R/train_${model}_s$s.log 2>&1 || { echo "실패: $name (로그 $R/train_${model}_s$s.log)"; continue; }
    CUDA_VISIBLE_DEVICES=$gpu python -u $CODE/evaluate.py --ckpt $R/$name/best.pt --workers 2 \
      > $R/eval_${model}_s$s.log 2>&1 || { echo "평가 실패: $name"; continue; }
    rm -f $R/$name/last.pt
    echo "[$(date +%H:%M)] GPU$gpu $name 끝: $(grep -h '공통7' $R/eval_${model}_s$s.log | tr -s ' ' | tr '\n' ' ')"
  done
}

run 0 convnext_tiny &
run 1 vit_small &
wait
echo "모두 끝. Output에서 xray_runs를 내려받으세요."
