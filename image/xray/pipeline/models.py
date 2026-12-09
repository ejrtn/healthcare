"""모델 생성과 이미지 변환.

timm으로 ImageNet 사전학습 가중치(Hugging Face Hub에서 내려받음)를 불러오고,
분류 헤드만 라벨 수에 맞게 새로 만든다 = 전이학습.

비교 쌍: CNN vs Transformer (구조 말고는 최대한 같은 조건)
  CNN         : convnext_tiny.fb_in22k_ft_in1k              (ConvNeXt-T, 28M)
  Transformer : vit_small_patch16_224.augreg_in21k_ft_in1k  (ViT-S/16, 22M)
  - 둘 다 ImageNet-21k(=22k)로 사전학습 → ImageNet-1k로 미세조정된 가중치
  - 둘 다 AdamW + 강한 증강 같은 최신 학습 방법으로 사전학습됨
  → 남는 큰 차이가 '합성곱(7x7 depthwise) vs self-attention'
"""
import timm
import torch
from torchvision import transforms

MODEL_ALIASES = {
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "vit_small": "vit_small_patch16_224.augreg_in21k_ft_in1k",
}


def build_model(name, num_classes, img_size=224, pretrained=True):
    name = MODEL_ALIASES.get(name, name)
    kwargs = {}
    # ViT/Swin은 입력 크기가 사전학습과 다르면 위치 임베딩을 보간해야 한다
    if any(k in name for k in ("vit", "swin", "deit")):
        kwargs["img_size"] = img_size
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, **kwargs)
    return model, name


def head_parameters(model):
    """새로 만든 분류 헤드의 파라미터 (1단계에서 이것만 학습)."""
    head = model.get_classifier()
    return list(head.parameters())


def set_backbone_trainable(model, trainable):
    head_ids = {id(p) for p in head_parameters(model)}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = trainable


def build_transforms(model, img_size, train):
    cfg = model.pretrained_cfg
    norm = transforms.Normalize(cfg.get("mean", (0.485, 0.456, 0.406)),
                                cfg.get("std", (0.229, 0.224, 0.225)))
    if train:
        # 좌우 뒤집기는 쓰지 않는다: 흉부 X-ray는 심장이 왼쪽에 있어 좌우가 의미를 가짐
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm,
    ])


def masked_bce(logits, target, pos_weight=None):
    """NaN 라벨(모름)은 손실에서 뺀 BCE."""
    mask = ~torch.isnan(target)
    t = torch.nan_to_num(target, nan=0.0)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, t, pos_weight=pos_weight, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)
