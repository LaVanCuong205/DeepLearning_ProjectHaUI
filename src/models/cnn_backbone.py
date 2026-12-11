"""CNN Visual Feature Extractor Backbone.

Hỗ trợ 2 chế độ nhánh CNN:
1. `resnet18` (Khuyên dùng cho ảnh thực tế đa luồng BDD100K/KITTI/LISA):
   Transfer Learning từ ResNet-18 (ImageNet) kết hợp khối Spatial Attention (CBAM)
   và Dual Global Pooling (Avg + Max) — nhận diện cực tốt làn đường, xe cộ, người đi bộ
   và đèn tín hiệu trong điều kiện thực tế (ngày/đêm/mưa/bóng râm).
2. `custom_pilotnet`:
   Kiến trúc 5 tầng Residual Conv gọn nhẹ lấy cảm hứng từ NVIDIA PilotNet + Spatial Attention.
"""

from __future__ import annotations

import logging
from typing import List, Sequence

import torch
import torch.nn as nn
import torchvision.models as tv_models

logger = logging.getLogger("haui_autodrive")


class SpatialAttention(nn.Module):
    """CBAM-style Spatial Attention focusing on salient road/traffic regions."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * attn


class ResidualConvStage(nn.Module):
    """Strided Conv + Residual refinement block with BatchNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 2) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class CNNVisualBackbone(nn.Module):
    """CNN visual backbone supporting pretrained ResNet-18 or custom PilotNet-Residual."""

    def __init__(
        self,
        in_channels: int = 3,
        channels: Sequence[int] = (24, 36, 48, 64, 96),
        embedding_dim: int = 128,
        dropout: float = 0.2,
        backbone_type: str = "resnet18",
        pretrained: bool = True,
        freeze_early_layers: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_type = backbone_type.lower()
        self.freeze_early_layers = freeze_early_layers
        self.frozen_stem: nn.Module | None = None

        if self.backbone_type == "resnet18" and in_channels == 3:
            weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
            try:
                base = tv_models.resnet18(weights=weights)
            except Exception as exc:
                logger.warning("Không tải được trọng số ImageNet ResNet-18 (%s), khởi tạo ngẫu nhiên.", exc)
                base = tv_models.resnet18(weights=None)

            # Split early frozen layers (conv1..layer2) from trainable semantic layer3
            # so frozen layers run under torch.no_grad() (reduces overfitting & saves RAM on real datasets)
            if freeze_early_layers:
                self.frozen_stem = nn.Sequential(
                    base.conv1,
                    base.bn1,
                    base.relu,
                    base.maxpool,
                    base.layer1,
                    base.layer2,
                )
                for p in self.frozen_stem.parameters():
                    p.requires_grad = False
                self.features = nn.Sequential(base.layer3)
            else:
                self.features = nn.Sequential(
                    base.conv1,
                    base.bn1,
                    base.relu,
                    base.maxpool,
                    base.layer1,
                    base.layer2,
                    base.layer3,
                )
            feat_ch = 256
        else:
            if len(channels) < 3:
                raise ValueError("cnn_channels cần ít nhất 3 tầng tích chập.")
            stages: List[nn.Module] = []
            prev_ch = in_channels
            for idx, ch in enumerate(channels):
                k = 5 if idx < 2 else 3
                s = 2 if idx < 4 else 1
                stages.append(ResidualConvStage(prev_ch, int(ch), kernel_size=k, stride=s))
                prev_ch = int(ch)
            self.features = nn.Sequential(*stages)
            feat_ch = prev_ch

        self.spatial_attention = SpatialAttention(kernel_size=7)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

        # Dual pooling (Avg + Max) preserves both global road layout and peak signals (traffic lights)
        self.projection = nn.Sequential(
            nn.Linear(feat_ch * 2, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.out_dim = embedding_dim

    def forward_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Return final spatial feature map before global pooling (used by Grad-CAM)."""
        if self.frozen_stem is not None:
            self.frozen_stem.eval()
            with torch.no_grad():
                x = self.frozen_stem(x)
        fmap = self.features(x)
        fmap = self.spatial_attention(fmap)
        return fmap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.forward_feature_map(x)
        avg_vec = self.avg_pool(fmap).flatten(1)
        max_vec = self.max_pool(fmap).flatten(1)
        pooled = torch.cat([avg_vec, max_vec], dim=1)
        return self.projection(pooled)
