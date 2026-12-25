"""Optimized CNN Visual Feature Extractor Backbone (v2) with Full CBAM Attention.

Hỗ trợ 3 chế độ nhánh CNN:
1. `mobilenet_v3_small` (Mặc định tối ưu v2 cho cả Ảnh & Video thời gian thực):
   Transfer Learning MobileNetV3-Small (ImageNet) tích hợp sẵn Squeeze-and-Excitation
   + khối Full CBAM (Channel Attention + Spatial Attention) và Dual Global Pooling.
   Tốc độ xử lý nhanh gấp 3–4 lần ResNet-18, chống overfitting tốt hơn trên dữ liệu thực tế.
2. `resnet18`:
   Transfer Learning ResNet-18 (`layer3`) + Full CBAM Attention.
3. `custom_pilotnet`:
   Kiến trúc 5 tầng Residual Conv gọn nhẹ + Full CBAM Attention.
"""

from __future__ import annotations

import logging
from typing import List, Sequence

import torch
import torch.nn as nn
import torchvision.models as tv_models

logger = logging.getLogger("haui_autodrive")


class ChannelAttention(nn.Module):
    """CBAM Channel Attention highlighting task-relevant semantic channels."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_v = torch.mean(x, dim=(2, 3))
        max_v = torch.amax(x, dim=(2, 3))
        w = self.sigmoid(self.mlp(avg_v) + self.mlp(max_v)).unsqueeze(-1).unsqueeze(-1)
        return x * w


class SpatialAttention(nn.Module):
    """CBAM Spatial Attention focusing on salient road/traffic regions."""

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


class CBAMBlock(nn.Module):
    """Full Convolutional Block Attention Module (Channel + Spatial Attention)."""

    def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction=reduction)
        self.spatial_attn = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


class ResidualConvStage(nn.Module):
    """Strided Conv + Residual refinement block with BatchNorm and SiLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 2) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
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
    """Optimized CNN visual backbone supporting MobileNetV3-Small, ResNet-18, or PilotNet."""

    def __init__(
        self,
        in_channels: int = 3,
        channels: Sequence[int] = (24, 36, 48, 64, 96),
        embedding_dim: int = 128,
        dropout: float = 0.25,
        backbone_type: str = "mobilenet_v3_small",
        pretrained: bool = True,
        freeze_early_layers: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_type = backbone_type.lower()
        self.freeze_early_layers = freeze_early_layers
        self.frozen_stem: nn.Module | None = None

        if self.backbone_type == "mobilenet_v3_small" and in_channels == 3:
            weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            try:
                base = tv_models.mobilenet_v3_small(weights=weights)
            except Exception as exc:
                logger.warning("Không tải được trọng số ImageNet MobileNetV3-Small (%s), khởi tạo ngẫu nhiên.", exc)
                base = tv_models.mobilenet_v3_small(weights=None)

            # MobileNetV3-Small features has 13 blocks (0..12); final channels = 576, 4x4 on 128x128
            # Using blocks 0..11 gives 96 channels at 4x4 or blocks 0..8 gives 48 channels at 8x8.
            # Using blocks 0..12 (576 channels) with 1x1 compression to 192 gives strong semantics & fast FPS!
            feat_list = list(base.features.children())
            if freeze_early_layers:
                # Freeze generic low-level blocks (0..6); fine-tune semantic blocks (7..12)
                self.frozen_stem = nn.Sequential(*feat_list[:7])
                for p in self.frozen_stem.parameters():
                    p.requires_grad = False
                self.features = nn.Sequential(
                    *feat_list[7:],
                    nn.Conv2d(576, 192, kernel_size=1, bias=False),
                    nn.BatchNorm2d(192),
                    nn.SiLU(inplace=True),
                )
            else:
                self.features = nn.Sequential(
                    *feat_list,
                    nn.Conv2d(576, 192, kernel_size=1, bias=False),
                    nn.BatchNorm2d(192),
                    nn.SiLU(inplace=True),
                )
            feat_ch = 192

        elif self.backbone_type == "resnet18" and in_channels == 3:
            weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
            try:
                base = tv_models.resnet18(weights=weights)
            except Exception as exc:
                logger.warning("Không tải được trọng số ImageNet ResNet-18 (%s), khởi tạo ngẫu nhiên.", exc)
                base = tv_models.resnet18(weights=None)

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

        self.cbam = CBAMBlock(feat_ch, reduction=8, kernel_size=7)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

        # Dual pooling (Avg + Max) preserves global road geometry & peak signals (traffic lights)
        self.projection = nn.Sequential(
            nn.Linear(feat_ch * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.SiLU(inplace=True),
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
        fmap = self.cbam(fmap)
        return fmap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.forward_feature_map(x)
        avg_vec = self.avg_pool(fmap).flatten(1)
        max_vec = self.max_pool(fmap).flatten(1)
        pooled = torch.cat([avg_vec, max_vec], dim=1)
        return self.projection(pooled)
