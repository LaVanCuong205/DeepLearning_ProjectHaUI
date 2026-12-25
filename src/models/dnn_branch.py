"""Optimized DNN Branches (v2): Residual Context DNN & Action-Guided Fusion Control DNN."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


class ContextDNNBranch(nn.Module):
    """Residual Deep Neural Network encoding 18-dim traffic & lane geometry features."""

    def __init__(
        self,
        input_dim: int = 18,
        hidden_dims: Sequence[int] = (64, 64),
        embedding_dim: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, int(h_dim)),
                    nn.LayerNorm(int(h_dim)),
                    nn.SiLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = int(h_dim)

        self.mlp = nn.Sequential(*layers)
        self.out_proj = nn.Sequential(
            nn.Linear(prev_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.SiLU(inplace=True),
        )
        self.skip_proj = nn.Linear(input_dim, embedding_dim)
        self.out_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.input_norm(x)
        h = self.mlp(x_norm)
        return self.out_proj(h) + 0.30 * self.skip_proj(x_norm)


class FusionControlDNN(nn.Module):
    """Gated Multi-Modal Fusion + Action-Guided Multi-Task Control Decision DNN (v2).

    Cải tiến v2:
    - Dùng LayerNorm + SiLU ổn định hơn BatchNorm khi suy luận từng khung hình video (batch=1).
    - Cơ chế Action-Guided Continuous Control: nối xác suất dự đoán 5 hành động vào đầu hồi quy
      góc lái, ga và phanh giúp đảm bảo nhất quán vật lý (ví dụ: STOP -> phanh cao, ga về 0).
    """

    def __init__(
        self,
        cnn_dim: int = 128,
        context_dim: int = 64,
        hidden_dims: Sequence[int] = (192, 96, 48),
        num_actions: int = 5,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        fused_dim = cnn_dim + context_dim

        # Learned modality gate dynamically weights visual CNN vs structured Context DNN
        self.modality_gate = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),
            nn.Softmax(dim=-1),
        )

        layers: List[nn.Module] = []
        prev_dim = fused_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, int(h_dim)),
                    nn.LayerNorm(int(h_dim)),
                    nn.SiLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = int(h_dim)

        self.decision_dnn = nn.Sequential(*layers)

        # Discrete Action Classification Head
        self.action_head = nn.Linear(prev_dim, num_actions)

        # Action-Guided Continuous Control Heads (latent + action_probs -> physical consistency)
        ctrl_in_dim = prev_dim + num_actions
        self.steering_head = nn.Sequential(
            nn.Linear(ctrl_in_dim, 24),
            nn.SiLU(inplace=True),
            nn.Linear(24, 1),
            nn.Tanh(),  # [-1.0, +1.0]
        )
        self.throttle_brake_head = nn.Sequential(
            nn.Linear(ctrl_in_dim, 24),
            nn.SiLU(inplace=True),
            nn.Linear(24, 2),
            nn.Sigmoid(),  # [0.0, 1.0] x 2
        )

    def forward(
        self, cnn_emb: torch.Tensor, ctx_emb: torch.Tensor
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        raw_concat = torch.cat([cnn_emb, ctx_emb], dim=1)
        gate_weights = self.modality_gate(raw_concat)  # [B, 2]

        # Residual-retaining modality modulation
        w_cnn = 0.5 + gate_weights[:, 0:1]
        w_ctx = 0.5 + gate_weights[:, 1:2]
        gated_fused = torch.cat([cnn_emb * w_cnn, ctx_emb * w_ctx], dim=1)

        latent = self.decision_dnn(gated_fused)
        action_logits = self.action_head(latent)
        action_probs = torch.softmax(action_logits, dim=-1)

        ctrl_feat = torch.cat([latent, action_probs], dim=1)
        steering = self.steering_head(ctrl_feat).squeeze(-1)
        tb = self.throttle_brake_head(ctrl_feat)
        throttle = tb[:, 0]
        brake = tb[:, 1]
        controls = torch.stack([steering, throttle, brake], dim=1)

        outputs = {
            "action_logits": action_logits,
            "steering": steering,
            "throttle": throttle,
            "brake": brake,
            "controls": controls,
            "gate_weights": gate_weights,
        }
        return outputs, latent
