# 흉부 X-ray: CNN vs Transformer 전이학습

## 질문
1. 구조 말고는 같은 조건으로 전이학습했을 때, CNN(ConvNeXt-T)과 Transformer(ViT-S/16) 중 어느 쪽이 흉부 X-ray 질병 분류를 더 잘하는가?
2. 학습한 병원(CheXpert, Stanford)이 아닌 **다른 병원(NIH)** 사진에서 어느 구조가 덜 떨어지는가?
3. 질병별로 차이가 다른가? (예: 사진 전체 비율을 봐야 하는 심비대 vs 작은 영역의 기흉)

## 모델: 구조 말고는 최대한 같게
| | CNN: ConvNeXt-T | Transformer: ViT-S/16 |
| --- | --- | --- |
| timm 이름 | `convnext_tiny.fb_in22k_ft_in1k` | `vit_small_patch16_224.augreg_in21k_ft_in1k` |
| 논문 | Liu et al., CVPR 2022 | Dosovitskiy et al., ICLR 2021 |
| 파라미터 | 약 28M | 약 22M |
| 사전학습 데이터 | ImageNet-22k → 1k | ImageNet-21k → 1k (같은 데이터, 이름만 다름) |
| 사전학습 방법 | AdamW, 강한 증강 | AdamW, 강한 증강(AugReg) |
| **핵심 연산** | **7×7 depthwise 합성곱** (가까운 영역끼리) | **self-attention** (196개 조각 전부끼리) |

- 크기 이름이 T와 S로 다르지만 파라미터·연산량(둘 다 약 4.5 GFLOPs)으로 맞춘 짝이다. ConvNeXt는 이름을 Swin에 맞춰서, ViT-S와 같은 크기가 ConvNeXt-T다 (ConvNeXt-S는 약 50M으로 2배).
- 두 모델 모두 X-ray는 본 적 없는 ImageNet 가중치에서 시작한다 (Hugging Face Hub에서 timm으로 받음).
- ConvNeXt는 ViT·Swin의 설계(조각 나누기 첫 층, 큰 커널, LayerNorm, GELU, MLP 모양 블록)를 CNN에 옮긴 모델이다. 그래서 둘의 차이가 "합성곱 vs attention"에 가장 가깝다.
- 흉부 X-ray 논문의 전통적 기준 모델인 DenseNet-121(CheXNet)은 쓰지 않았다. ViT-S와 나온 해·크기·사전학습 데이터·학습 방법이 모두 달라, 차이가 구조 때문인지 구분할 수 없기 때문이다.

## 데이터 (원본에서 `preprocess.py`로 224×224로 줄인 것)
| 역할 | 세트 | 설명 |
| --- | --- | --- |
| 학습 | CheXpert train 정면의 90% (약 17만 장) | 데이터가 많은 쪽으로 학습 |
| 검증 | CheXpert train에서 **환자 단위로** 뗀 10% | best epoch 선택에만 사용 |
| 같은 병원 test | CheXpert valid 정면 (약 200장) | 전문의 합의 라벨. 작아서 구간이 넓음 |
| **다른 병원 test (메인)** | **NIH 공식 test (약 2.5만 장)** | 학습 중 한 번도 보지 않음 |
| 다른 병원 test (추가) | NIH train (약 8.6만 장) | 모델이 NIH를 전혀 안 봤으므로 test로 사용 가능 |

- 두 데이터셋 공통 질병 7개(무기폐, 심비대, 경화, 부종, 흉수, 폐렴, 기흉)만 학습하고 평가한다. 다른 질병만 있는 사진은 7개 모두 음성인 사진으로 학습에 남는다.
- CheXpert는 CSV의 `Frontal/Lateral` 열로 정면 사진만 쓴다 (NIH는 정면만 있음).
- CheXpert 불확실(-1) 라벨은 손실과 평가에서 제외한다 (`--uncertain ignore`, CheXpert 논문의 U-Ignore).
- 반대 방향(NIH로 학습 → CheXpert test)은 `--train-set nih`.

## 학습 방법 (두 모델 똑같이)
- 224px, batch 64, AdamW(wd 0.05), AMP, seed 42
- 1 epoch: 몸통 고정, 새 분류 부분(→ 7개 질병)만 학습 (lr 1e-3)
- 이후 7 epoch: 전체 미세조정. 몸통 lr 1e-4, 분류 부분 1e-3, warmup 5% + cosine
- 증강: 작은 회전·이동·확대, 밝기·대비. 좌우 뒤집기는 쓰지 않음 (심장이 왼쪽에 있어 좌우가 의미를 가짐)
- 출력은 질병마다 sigmoid (한 사진에 여러 질병 가능 → 다중 라벨, BCE 손실)

### 추가 실험: 사전학습 없이 처음부터 (`--no-pretrained`)
- 질문: 두 모델의 차이가 작은 것이 **둘 다 큰 데이터로 잘 사전학습된 가중치에서 시작했기 때문**인가?
- 구조는 같고 가중치만 무작위에서 시작한다. 1단계(분류 부분만 학습)는 끈다 (몸통도 무작위라 고정할 이유가 없음).
- 30 epoch, 나머지 설정(lr, 증강, batch)은 위와 같다. 두 모델에 같은 설정을 쓰는 것이 목적이라 논문의 ImageNet 학습법(300 epoch, Mixup·CutMix·RandAugment 등 강한 증강)은 따르지 않는다.
- 한계: ViT는 처음부터 학습할 때 강한 증강과 긴 학습에 크게 의존한다고 알려져 있어, 이 설정은 ViT에 불리할 수 있다.

## 평가
- 질병별 AUROC와 7개 평균, 환자 단위 bootstrap 95% 구간
- 두 모델 차이는 `compare.py`의 paired bootstrap: 차이의 95% 구간이 0을 포함하지 않으면 차이가 있다고 본다

## 결과 (seed 42 기준, seed 43·44 반복은 아래 '학습 seed 반복')
원본 기록: [`results/`](results/) (예측 CSV, `eval_results.json`, `train_log.json`, 로그, `compare_*.txt`)

### 공통 7개 평균 AUROC
| test 세트 | CNN (ConvNeXt-T) | ViT (ViT-S/16) | 차이 ViT−CNN [95% 구간] |
| --- | --- | --- | --- |
| **NIH test (다른 병원, 25,596장)** | **0.7938** [0.787, 0.800] | 0.7856 [0.778, 0.792] | **−0.0082 [−0.0119, −0.0045]** → 차이 있음 |
| CheXpert valid (같은 병원, 202장) | 0.8548 [0.820, 0.889] | 0.8384 [0.784, 0.892] | −0.0163 [−0.0486, +0.0148] → 판단 불가 |
| 같은 병원 → 다른 병원 하락 | −0.061 | −0.053 | |

### 질병별 AUROC (NIH test)
| 질병 | 양성 | CNN | ViT | ViT−CNN |
| --- | --- | --- | --- | --- |
| Atelectasis | 3,279 | 0.759 | 0.748 | −0.011 |
| Cardiomegaly | 1,069 | 0.878 | 0.870 | −0.008 |
| Consolidation | 1,815 | 0.722 | 0.732 | +0.010 |
| Edema | 925 | 0.810 | 0.801 | −0.009 |
| Effusion | 4,658 | 0.826 | 0.821 | −0.005 |
| Pneumonia | 555 | 0.700 | 0.690 | −0.010 |
| Pneumothorax | 2,665 | 0.862 | 0.838 | **−0.025** |

### 학습 (Kaggle T4 1장)
| | CNN | ViT |
| --- | --- | --- |
| 전체 시간 (8 epoch, 검증 포함) | 1.77시간 | **1.11시간** |
| 전체 미세조정 1 epoch | 13.9분 | 8.6분 |
| best epoch (검증 mAUC) | 5 (0.8263) | 7 (0.8212) |
| 마지막 epoch 검증 mAUC | 0.8145 | 0.8205 |

검증 mAUC 흐름 (epoch 1~8)
- CNN: 0.709 → 0.806 → 0.821 → 0.825 → **0.826** → 0.824 → 0.818 → 0.815 (5 이후 학습 손실은 계속 줄고 검증은 떨어짐 → 과적합)
- ViT: 0.712 → 0.793 → 0.806 → 0.808 → 0.815 → 0.821 → **0.821** → 0.821 (끝까지 오르다 평평)

### 해석
1. **다른 병원(NIH)에서 CNN이 조금 낫다 (+0.008).** 2.5만 장이라 구간이 좁고 0을 포함하지 않는다. 7개 중 6개 질병에서 CNN이 높고, 가장 큰 차이는 기흉(−0.025)이다. 기흉은 폐 가장자리의 얇은 선이라, 가까운 영역을 촘촘히 보는 합성곱에 유리하다는 해석과 맞는다. 반대로 사진 전체 비율을 보는 심비대는 차이가 작다 (−0.008).
2. **같은 병원(CheXpert valid)은 판단할 수 없다.** 202장뿐이라 구간이 ±0.03이다. 기흉 −0.12, 경화 +0.04처럼 질병별 차이가 커 보여도 양성이 7~32장이라 의미를 두기 어렵다.
3. **다른 병원으로 갈 때 떨어지는 폭은 비슷하다** (CNN −0.061, ViT −0.053). "Transformer가 다른 병원에서 더 강하다"는 근거는 이 실험에서 나오지 않았다. 다만 CheXpert valid가 작아 하락 폭 자체도 불확실하다.
4. **ViT가 1.6배 빠르다** (같은 T4, 같은 batch). 정확도 차이 0.008을 시간 0.66시간과 바꿀지는 쓰임새에 달렸다.
5. paired bootstrap 구간은 test 사진을 다시 뽑는 흔들림만 반영하고 학습 seed에 따른 흔들림은 반영하지 않는다 → seed 43·44로 반복했다 (아래). **NIH에서 CNN이 낫다는 결론은 seed 3개 모두에서 유지됐다.**
6. 두 모델의 epoch별 곡선 모양이 달라 (CNN은 5에서 정점 후 과적합, ViT는 7까지 상승), 8 epoch 고정 설정이 어느 한쪽에 유리했을 수 있다. 둘 다 검증으로 best epoch를 골랐으므로 test 선택 편향은 없다.

### 학습 seed 반복 (사전학습 CNN·ViT, seed 42·43·44)
검증 분할은 seed 42로 고정(`--split-seed 42`)하고 학습 무작위성(헤드 초기값, 섞는 순서, 증강, dropout)만 바꿨다. 기록: `results/seeds_*.json` (`pipeline/seeds.py`).

**NIH test (다른 병원, 25,596장)**

| seed | CNN | ViT | ViT−CNN [95% 구간] |
| --- | --- | --- | --- |
| 42 | 0.7938 | 0.7856 | −0.0082 [−0.0119, −0.0045] |
| 43 | 0.7932 | 0.7842 | −0.0089 [−0.0126, −0.0052] |
| 44 | 0.7967 | 0.7908 | −0.0059 [−0.0091, −0.0025] |
| **평균 ± sd** | 0.7946 ± 0.0019 | 0.7869 ± 0.0035 | **−0.0077 ± 0.0016** |

- seed 3개 모두 CNN이 높고, 세 번 모두 구간이 0을 포함하지 않는다. 차이(0.008)가 seed 간 흔들림(sd 0.002~0.004)보다 크다.
- seed 3개의 예측을 평균한 모델끼리도 −0.0076 [−0.0106, −0.0044].
- 질병별로는 기흉(−0.019), 폐렴(−0.015), 무기폐(−0.009), 흉수(−0.004)에서 세 seed 모두 CNN이 높다. 경화(−0.000)·심비대(−0.003)·부종(−0.005)은 seed마다 갈린다.
  seed 42에서 ViT가 높았던 경화(+0.010)는 seed 평균으로 차이가 없어졌다 → 질병 하나의 0.01 차이는 seed 흔들림 안에 있다.

**CheXpert valid (같은 병원, 202장)**

| seed | CNN | ViT | ViT−CNN [95% 구간] |
| --- | --- | --- | --- |
| 42 | 0.8548 | 0.8384 | −0.0163 [−0.0486, +0.0148] |
| 43 | 0.8500 | 0.8475 | −0.0025 [−0.0274, +0.0226] |
| 44 | 0.8606 | 0.8255 | −0.0350 [−0.0655, −0.0040] |
| 평균 ± sd | 0.8551 ± 0.0053 | 0.8371 ± 0.0110 | −0.0180 ± 0.0163 |

- 부호는 세 번 모두 CNN 쪽이지만 구간이 0을 넘는 건 1/3, seed 평균 예측끼리도 −0.020 [−0.048, +0.004] → 여전히 판단 불가. 202장으로는 seed 흔들림(sd 0.016)이 차이만큼 크다.
- 기흉은 세 seed 모두 CNN이 크게 높다(평균 −0.098, 양성 7장이라 참고만).

## 추가 실험 결과: 사전학습 vs 처음부터 (2×2, seed 42)
공통 7개 평균 AUROC. 처음부터 학습은 30 epoch (CNN 7.0시간, ViT 4.7시간), 둘 다 best epoch 26.

| | 검증 (CheXpert, 같은 병원, 1.9만 장) | **NIH test (다른 병원)** | CheXpert valid (202장) |
| --- | --- | --- | --- |
| CNN 사전학습 | 0.826 | 0.794 | 0.855 |
| ViT 사전학습 | 0.821 | 0.786 | 0.838 |
| CNN 처음부터 | 0.781 | 0.737 | 0.811 |
| ViT 처음부터 | 0.777 | **0.699** | 0.791 |

| 비교 (NIH test, paired bootstrap) | 차이 [95% 구간] |
| --- | --- |
| ViT − CNN, 사전학습 | −0.008 [−0.012, −0.005] |
| **ViT − CNN, 처음부터** | **−0.037 [−0.044, −0.031]** |
| 처음부터 − 사전학습, CNN | −0.057 [−0.064, −0.051] |
| **처음부터 − 사전학습, ViT** | **−0.086 [−0.094, −0.079]** |

해석
1. **사전학습을 빼면 구조 차이가 4.5배 커진다** (0.008 → 0.037). 사전학습 ViT와 CNN의 차이가 작았던 것은 큰 데이터로 사전학습한 가중치가 ViT의 약점을 메웠기 때문이라는 가설과 맞는다.
2. **ViT가 사전학습에 더 의존한다** (CNN −0.057, ViT −0.086). AugReg 논문(4.2절)의 "이 정도 데이터에서는 처음부터 학습이 전이학습을 따라잡기 어렵다"와 같은 방향이다.
3. **같은 병원 검증에서는 처음부터 학습한 두 모델이 거의 같다** (0.781 vs 0.777). 차이는 **다른 병원(NIH)에서** 벌어진다. 처음부터 학습한 ViT는 학습한 병원에서는 CNN만큼 맞히지만, 다른 병원으로 일반화하는 힘이 약하다. 합성곱의 "가까운 픽셀끼리 관련 있다"는 가정이 병원이 바뀌어도 통하는 특징을 배우게 돕는다는 해석이 가능하다 (이 실험만으로 원인을 확정할 수는 없음).
4. 질병별로는 처음부터 학습한 ViT가 폐렴(0.539, 거의 무작위), 기흉(0.694), 심비대(0.795, CNN 0.861)에서 특히 약하다.
5. 두 모델 모두 26 epoch 이후 검증 점수가 평평해졌다 (cosine으로 lr이 0에 가까워짐). 더 길게 학습하면 오를 여지는 있지만, 사전학습 모델과의 격차를 메울 정도인지는 알 수 없다.
6. 한계: 이 2×2는 seed 1개(처음부터 학습은 30 epoch라 반복하지 않음), 증강은 약하게 (논문의 ImageNet 학습법은 따르지 않음). ViT는 강한 증강과 긴 학습에 더 의존한다고 알려져 있어 이 설정이 ViT에 불리할 수 있다.

## 폴더 구조
```
xray/
├── pipeline/     학습·평가·분석 (Kaggle 데이터셋 python-code에는 이 폴더 내용을 올린다)
├── api/          모델 서버 (FastAPI, JSON만)
├── web/          웹 페이지 1개 (FastAPI, 모델 서버를 호출만 함)
├── results/      예측 CSV, 평가·비교·분석 결과 (저장소에 포함)
├── checkpoints/  best.pt          (git 제외, 크기 큼)
├── data/         <세트>.npy + .txt (git 제외, preprocess.py 결과)
├── uploads/      웹에서 올린 사진 기록 (git 제외)
└── archive/      Kaggle에서 받은 결과 zip (git 제외)
```

### pipeline/
| 파일 | 역할 |
| --- | --- |
| `preprocess.py` | 원본(NIH PNG, CheXpert JPG) → 224×224 흑백 배열 파일. 비율 유지 + 검은 여백 (CPU만 사용) |
| `data.py` | 전처리 결과를 같은 형식으로 로드, 정면만, 환자 단위 분할 |
| `models.py` | timm 모델 생성, 이미지 변환, NaN 제외 BCE |
| `train.py` | 학습 (헤드만 1 epoch → 전체 미세조정, `--no-pretrained`면 처음부터), 시간 제한 시 저장·이어서 학습 |
| `evaluate.py` | test 세트별 AUROC + 95% 구간, 이미지별 예측 CSV |
| `compare.py` | 두 모델 차이 paired bootstrap |
| `metrics.py` | AUROC, bootstrap |
| `subgroup.py` | 촬영 방식(AP/PA)·성별·나이별 AUROC, 음성 사진에서 촬영 방식을 가르는 정도 (예측 CSV만, GPU 불필요) |
| `errors.py` | TP/FP/FN/TN 사진을 한 그림에 + Grad-CAM (ConvNeXt 7×7, ViT 14×14) |

## 웹 데모 (모델 서버와 웹을 분리)
```
브라우저 ──(페이지)── web/  :8000   페이지와 모델 서버 주소만 준다
    └────(JSON)──── api/  :8001   모델 로드, 224로 맞추기, 예측 + Grad-CAM, 기록 저장
```
- 모델: 사전학습 ConvNeXt-T (`checkpoints/chexpert_convnext_tiny_f1_s42/best.pt`), 공통 7개 질병.
  - CNN을 고른 이유: 기흉(폐 가장자리의 얇은 선)처럼 질병마다 특정 위치의 작은 소견을 봐야 한다. 가까운 영역을 촘촘히 보는 합성곱이 이 특성에 맞고, 실제로 다른 병원(NIH) test에서 ViT보다 높았다 (평균 +0.008, 기흉 +0.025). ViT의 장점인 학습 속도(1.6배)보다 이쪽을 택했다.
- 두 서버는 따로 띄우고 따로 고친다. 웹은 모델·torch를 불러오지 않고, 모델 서버는 화면이 없다. 모델 서버 주소는 `XRAY_API_URL`, 허용할 웹 주소는 `XRAY_WEB_ORIGIN`(CORS)로 바꾼다.

```bash
cd image/xray
python -m venv .venv                            # 가상 환경 (git 제외)
# 모델 서버용 (웹용 포함). torch는 CPU 버전
.venv/Scripts/python -m pip install -r api/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
# 웹만 따로 띄우는 곳이라면 web/requirements.txt (fastapi, uvicorn)만 있으면 된다

.venv/Scripts/python -m uvicorn api.main:app --port 8001     # 모델 서버 (먼저)
.venv/Scripts/python -m uvicorn web.app:app --port 8000      # 웹 → http://localhost:8000
```

페이지에서 할 수 있는 것 (탭 2개)
- **업로드:** PNG/JPG/npy. npy는 한 장 `(H, W)` 또는 여러 장 `(N, H, W)`(여러 장이면 몇 번째인지 지정).
  크기가 제각각인 사진은 모델 서버가 **학습 때와 같은 방법으로 224×224로 맞춘다** (`api/inference.py`의 `resize_to_224`:
  비율을 유지한 채 긴 변을 224로 줄이고 남는 곳은 검은색, `preprocess.py --resize pad`와 같음). 화면에 `원본 1000×800 → 224×224`처럼 표시.
- **업로드 목록:** 올린 사진마다 224 사진과 예측 결과를 `uploads/<id>/`에 저장해 두고, 누르면 모델을 다시 돌리지 않고 그대로 다시 본다. 삭제 가능 (두 번 눌러 확인).
- 결과: 7개 질병 확률, **NIH test 중 상위 %**(확률이 보정되지 않아 순위를 함께 봄, 기준은 `results/.../preds_nih_test.csv`), 질병별 Grad-CAM (표의 행을 누르면 바뀜).
- 확인: 서버가 계산한 확률과 Kaggle 평가 때 저장한 확률의 차이 최대 0.0013 (NIH test 5장, GPU 반정밀도 vs CPU). CPU에서 한 장에 약 0.4초 (7개 질병 Grad-CAM 포함).

API (`api/main.py`)
| | |
| --- | --- |
| `GET /info` | 모델, 라벨 |
| `POST /predict` | 업로드 예측 (`image`, `index`) → 224로 맞춰 예측하고 기록에 저장 |
| `GET /uploads` | 올린 기록 목록 (최근 것부터) |
| `GET /uploads/{id}` | 기록 다시 보기 (저장된 결과) |
| `DELETE /uploads/{id}` | 기록 지우기 |

## Kaggle 실행
노트북 셀에서는 명령 앞에 `!`를 붙이거나 셀 첫 줄에 `%%bash`를 쓴다. 코드는 **`pipeline/` 폴더의 파일들**을 Kaggle 데이터셋 `python-code`로 올린다 (폴더 구조 없이 파일만 올리므로 아래 명령은 그대로).
Kaggle 세션은 12시간 제한이 있으므로 **세션 하나에 한 가지 일**만 한다.

**세션 0: 전처리** (한 번만, Accelerator **None(CPU)**, Save & Run All)
학습 때마다 작은 이미지 파일 수십만 개를 열고 압축을 풀면 GPU보다 파일 읽기가 병목이 된다 (이전 실행이 12시간을 넘긴 원인).
원본에서 한 번만 224로 줄여 세트마다 배열 파일 하나로 저장한다. 원본은 그대로 둔다.
- input: `nih-chest-xrays/data`(NIH 원본), `ashery/chexpert`(CheXpert small), `python-code`
```bash
%%bash
CODE=/kaggle/input/datasets/yoodeoksu/python-code
python -u $CODE/preprocess.py --out /kaggle/working/xray224
```
- 결과: `nih_train_224`, `nih_test_224`, `chexpert_train_224`, `chexpert_valid_224` 각각 `.npy` + `.csv`, 그리고 `preview_*.png` (합계 약 15GB)
- `preview_*.png`로 줄인 결과(여백, 방향)를 눈으로 확인한다.
- 끝나면 Output에서 New Dataset으로 `x-ray-224` 데이터셋을 만든다 → 경로 `/kaggle/input/datasets/yoodeoksu/x-ray-224/xray224` (`data.py`의 기본값). 다른 경로면 `--data-root`로 준다.

**세션 A: 학습** (GPU T4, Internet ON, Save & Run All). 모델마다 따로 (다른 노트북이면 동시에 가능)
```bash
%%bash
CODE=/kaggle/input/datasets/yoodeoksu/python-code
mkdir -p /kaggle/working/xray_runs
# tee: 진행 로그를 파일로도 남김 (셀 출력은 셀이 끝나야 보이므로)
python -u $CODE/train.py --model convnext_tiny 2>&1 | tee /kaggle/working/xray_runs/train_cnn.log
# ViT: --model vit_small, 로그 이름 train_vit.log
```
- 첫 줄 `[device]`에 GPU 이름(T4 등)이 나오는지 확인한다. `CPU로 학습`이면 Accelerator 설정이 꺼진 것이다.
- 200 step마다 `장/초`와 `epoch 남은 시간`이 출력된다.
- `--time-limit-hours`(기본 10.5시간)가 지나면 epoch 중간이라도 `last.pt`를 저장하고 `[pause]`로 멈춘다. 끝까지 가면 `[done]`.

**세션 B: 이어서 학습** (`[pause]`로 끝났을 때만)
1. Add Input → Your Work → 세션 A 노트북의 출력을 추가하고, `!find /kaggle/input -name last.pt` 로 경로를 찾는다.
2. 이어서 학습한다. 학습 설정은 `last.pt` 안의 것을 그대로 쓰고, 멈춘 batch부터 같은 순서로 이어간다.
```bash
%%bash
CODE=/kaggle/input/datasets/yoodeoksu/python-code
mkdir -p /kaggle/working/xray_runs
python -u $CODE/train.py --resume /kaggle/input/<세션 A 출력>/xray_runs/chexpert_convnext_tiny_f1_s42/last.pt     2>&1 | tee /kaggle/working/xray_runs/train_cnn_2.log
```
- 이전 세션의 `best.pt`도 새 출력 폴더로 복사되어, 더 좋은 epoch이 나오면 덮어쓴다.
- 또 `[pause]`가 나오면 이번 세션 출력을 input으로 붙여 반복한다.

**세션 C: 평가와 비교** (두 모델 모두 `[done]` 뒤)
두 모델의 마지막 학습 세션 출력을 input으로 붙인다. input은 읽기 전용이라 결과는 `--out-dir`로 working에 쓴다.
```bash
%%bash
CODE=/kaggle/input/datasets/yoodeoksu/python-code
A=/kaggle/input/<CNN 출력>/xray_runs/chexpert_convnext_tiny_f1_s42
B=/kaggle/input/<ViT 출력>/xray_runs/chexpert_vit_small_f1_s42
R=/kaggle/working/xray_runs

# 기본 평가 세트: nih_test, chexpert_valid (NIH train 8.6만 장은 --sets nih_train으로 추가)
python $CODE/evaluate.py --ckpt $A/best.pt --out-dir $R/cnn
python $CODE/evaluate.py --ckpt $B/best.pt --out-dir $R/vit

# CNN(A) vs ViT(B)
python $CODE/compare.py $R/cnn/preds_nih_test.csv $R/vit/preds_nih_test.csv
python $CODE/compare.py $R/cnn/preds_chexpert_valid.csv $R/vit/preds_chexpert_valid.csv
```

**세션 D: seed 반복** (T4×2, 세션 하나)
사전학습 CNN과 ViT를 seed 43, 44로 다시 학습하고 평가한다. GPU 0은 CNN, GPU 1은 ViT를 동시에 돌린다.
검증 분할은 seed 42와 같게 고정해(`--split-seed 42`) 학습 무작위성(헤드 초기값, 섞는 순서, 증강, dropout)만 바뀐다.
```bash
!bash /kaggle/input/datasets/yoodeoksu/python-code/run_seeds.sh
```
끝나면 `xray_runs/chexpert_*_f1_s43`, `_s44` 폴더의 csv·json을 `results/`에 넣고 로컬에서 정리한다.
```bash
python pipeline/seeds.py --runs results --seeds 42 43 44                    # NIH test
python pipeline/seeds.py --runs results --seeds 42 43 44 --set chexpert_valid
```

빠른 확인(경로·속도)은 학습 명령에 `--limit 2000 --epochs 2 --run-name smoke`를 붙인다.

결과 파일:
- 학습 폴더: `best.pt`, `last.pt`(이어서 학습용), `train_log.json`(epoch별 기록, `epoch_sec` = 학습+검증 시간), `val_split.csv`
- 평가 폴더: `preds_<세트>.csv`, `eval_results.json`
- `.pt` 파일은 크니 저장소에는 json과 csv만 가져온다.

## 이전 노트북(`experiments/x-ray-densenet121.ipynb`)과 다른 점
- 전처리를 원본에서 다시 했다. 이전에는 비율과 상관없이 320×320으로 늘려 CheXpert가 눌렸고, 지금은 비율을 유지하고 남는 곳을 검은색으로 채운다 (심장·흉곽 비율 보존).
- **모델 선택에 test를 쓰지 않음.** 이전에는 NIH 공식 test로 best epoch를 골라 test 점수가 실제보다 좋게 나올 수 있었다.
- 라벨 매칭을 부분 문자열이 아니라 `|`로 나눈 항목과 정확히 비교한다.
- CheXpert 불확실 라벨을 1로 바꾸지 않고 제외한다.
- 좌우 뒤집기 증강을 뺐다.
- 점수에 95% 구간을 붙이고, 모델 차이를 paired bootstrap으로 확인한다.

## 한계
- CheXpert는 Kaggle의 small 버전(원본을 이미 줄인 것)에서 시작한다. NIH는 1024×1024 원본에서 줄인다. 두 데이터셋의 원본 해상도와 압축 방식(JPG vs PNG) 차이도 다른 병원 성능 차이에 섞여 있을 수 있다.
- 224로 줄여 얇은 기흉 선 같은 작은 소견이 흐려질 수 있다 (두 모델의 사전학습 크기에 맞춘 선택).
- 사전학습은 ImageNet 가중치만 쓴다. TorchXRayVision·RAD-DINO 같은 X-ray 사전학습 가중치는 NIH·CheXpert로 이미 학습된 것이 있어, 쓰면 외부 test가 깨끗하지 않다.
- NIH와 CheXpert 라벨은 모두 판독 보고서에서 자동 추출한 것이라 틀린 라벨이 섞여 있다 (CheXpert valid만 전문의 합의).
- 두 모델의 파라미터 수가 완전히 같지는 않다 (28M vs 22M).

## 다음 단계 후보
- 기준점(threshold)과 calibration: CheXpert 검증셋에서 정한 기준점을 NIH에 그대로 쓰면 민감도·특이도가 얼마나 바뀌는지 (예측 CSV만으로 가능, GPU 불필요)
- Grad-CAM(ConvNeXt) / attention map(ViT)으로 모델이 어디를 보는지 비교
- AP/PA 촬영 방식별로 점수를 나눠, 다른 병원에서 떨어지는 원인 분석
- LP-FT(Kumar et al., ICLR 2022): 헤드를 먼저 학습하는 단계가 다른 병원 성능에 주는 효과 (`--freeze-epochs 0` vs `1`)

## 참고 논문
- Liu et al., A ConvNet for the 2020s (ConvNeXt), CVPR 2022
- Dosovitskiy et al., An Image is Worth 16x16 Words (ViT), ICLR 2021
- Steiner et al., How to train your ViT? (AugReg), TMLR 2022
- Irvin et al., CheXpert, AAAI 2019 — 불확실 라벨 처리
- Wang et al., ChestX-ray8, CVPR 2017 — NIH 데이터셋과 공식 분할
- Zech et al., PLOS Medicine 2018 — 다른 병원 데이터에서 성능이 떨어지는 문제
