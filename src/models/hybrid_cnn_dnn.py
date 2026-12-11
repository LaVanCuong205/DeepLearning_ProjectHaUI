"""Complete Hybrid CNN + DNN Model for Autonomous Car Control with Grad-CAM."""

from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.models.cnn_backbone import CNNVisualBackbone
from src.models.dnn_branch import ContextDNNBranch, FusionControlDNN


class HybridCNNDNNController(nn.Module):
    """End-to-End Hybrid CNN + DNN Autonomous Car Control Architecture.

    Kiến trúc tổng thể:
        [Ảnh đường YUV 3x128x128] ──> CNNVisualBackbone (5 tầng Conv Residual + Spatial Attention) ──┐
                                                                                                     ├──> Gated Fusion + Decision DNN ──> Action (5 lớp) + (Steering, Throttle, Brake)
        [Vector ngữ cảnh 18 chiều] ──> ContextDNNBranch (MLP + BatchNorm + Skip Connection) ─────────┘
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        m_cfg = config["model"]
        c_cfg = config["control"]

        self.cnn_backbone = CNNVisualBackbone(
            in_channels=int(m_cfg.get("cnn_in_channels", 3)),
            channels=m_cfg.get("cnn_channels", [24, 36, 48, 64, 96]),
            embedding_dim=int(m_cfg.get("cnn_embedding_dim", 128)),
            dropout=float(m_cfg.get("cnn_dropout", 0.2)),
            backbone_type=str(m_cfg.get("cnn_backbone_type", "resnet18")),
            pretrained=bool(m_cfg.get("cnn_pretrained", True)),
            freeze_early_layers=bool(m_cfg.get("cnn_freeze_early_layers", True)),
        )
        self.context_dnn = ContextDNNBranch(
            input_dim=int(c_cfg.get("context_feature_dim", 18)),
            hidden_dims=m_cfg.get("context_hidden_dims", [64, 64]),
            embedding_dim=int(m_cfg.get("context_embedding_dim", 64)),
            dropout=float(m_cfg.get("context_dropout", 0.15)),
        )
        self.fusion_dnn = FusionControlDNN(
            cnn_dim=self.cnn_backbone.out_dim,
            context_dim=self.context_dnn.out_dim,
            hidden_dims=m_cfg.get("fusion_hidden_dims", [192, 96, 48]),
            num_actions=int(c_cfg.get("num_actions", 5)),
            dropout=float(m_cfg.get("fusion_dropout", 0.25)),
        )

    def forward(
        self, image: torch.Tensor, context: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        cnn_emb = self.cnn_backbone(image)
        ctx_emb = self.context_dnn(context)
        outputs, _ = self.fusion_dnn(cnn_emb, ctx_emb)
        return outputs

    def count_parameters(self) -> Dict[str, int]:
        """Return trainable parameter breakdown per architectural component."""
        cnn_params = sum(p.numel() for p in self.cnn_backbone.parameters() if p.requires_grad)
        ctx_params = sum(p.numel() for p in self.context_dnn.parameters() if p.requires_grad)
        fusion_params = sum(p.numel() for p in self.fusion_dnn.parameters() if p.requires_grad)
        return {
            "cnn_backbone": cnn_params,
            "context_dnn": ctx_params,
            "fusion_control_dnn": fusion_params,
            "total_trainable": cnn_params + ctx_params + fusion_params,
        }

    def compute_gradcam(
        self,
        image: torch.Tensor,
        context: torch.Tensor,
        target_class: Optional[int] = None,
        output_size: tuple[int, int] = (240, 320),
    ) -> np.ndarray:
        """Compute Grad-CAM saliency heatmap [H, W] in [0, 1] from final CNN feature map."""
        was_training = self.training
        self.eval()

        img = image.detach().clone().requires_grad_(True)
        ctx = context.detach().clone()

        fmap = self.cnn_backbone.forward_feature_map(img)
        fmap.retain_grad()

        avg_vec = self.cnn_backbone.avg_pool(fmap).flatten(1)
        max_vec = self.cnn_backbone.max_pool(fmap).flatten(1)
        cnn_emb = self.cnn_backbone.projection(torch.cat([avg_vec, max_vec], dim=1))
        ctx_emb = self.context_dnn(ctx)
        outputs, _ = self.fusion_dnn(cnn_emb, ctx_emb)

        logits = outputs["action_logits"]
        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1)[0].item())

        self.zero_grad(set_to_none=True)
        score = logits[0, target_class]
        score.backward()

        grads = fmap.grad[0]  # [C, h, w]
        acts = fmap.detach()[0]  # [C, h, w]
        weights = torch.mean(grads, dim=(1, 2), keepdim=True)
        cam = torch.relu(torch.sum(weights * acts, dim=0)).cpu().numpy()

        cam_max = float(cam.max())
        if cam_max > 1e-8:
            cam = cam / cam_max
        else:
            cam = np.zeros_like(cam)

        cam_resized = cv2.resize(cam, (output_size[1], output_size[0]), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)

        if was_training:
            self.train()
        return cam_resized
