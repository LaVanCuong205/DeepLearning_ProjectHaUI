"""DNN Branches: Structured Traffic Context DNN and Multi-Task Control Decision DNN."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


class ContextDNNBranch(nn.Module):
    """Deep Neural Network branch encoding 18-dim traffic & lane geometry features."""

    def __init__(
        self,
        input_dim: int = 18,
        hidden_dims: Sequence[int] = (64, 64),
        embedding_dim: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, int(h_dim)),
                    nn.BatchNorm1d(int(h_dim)),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = int(h_dim)

        self.mlp = nn.Sequential(*layers)
        self.out_proj = nn.Sequential(
            nn.Linear(prev_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.skip_proj = nn.Linear(input_dim, embedding_dim)
        self.out_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mlp(x)
        return self.out_proj(h) + 0.25 * self.skip_proj(x)


class FusionControlDNN(nn.Module):
    """Gated Multi-Modal Fusion + Deep Neural Network Control Head.

    Hợp nhất đặc trưng thị giác từ nhánh CNN và đặc trưng ngữ cảnh từ nhánh DNN
    thông qua cơ chế Gated Fusion, sau đó đưa qua mạng DNN nhiều lớp để dự đoán:
      - Hành động điều khiển rời rạc (5 lớp)
      - Tín hiệu điều khiển liên tục: góc lái (steering), ga (throttle), phanh (brake)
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

        # Learned modality gate dynamically weights visual CNN vs structured DNN features
        self.modality_gate = nn.Sequential(
            nn.Linear(fused_dim, 2),
            nn.Softmax(dim=-1),
        )

        layers: List[nn.Module] = []
        prev_dim = fused_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, int(h_dim)),
                    nn.BatchNorm1d(int(h_dim)),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = int(h_dim)

        self.decision_dnn = nn.Sequential(*layers)

        # Multi-Task Output Heads
        self.action_head = nn.Linear(prev_dim, num_actions)
        self.steering_head = nn.Sequential(
            nn.Linear(prev_dim, 1),
            nn.Tanh(),  # [-1.0, +1.0]
        )
        self.throttle_brake_head = nn.Sequential(
            nn.Linear(prev_dim, 2),
            nn.Sigmoid(),  # [0.0, 1.0] x 2
        )

    def forward(
        self, cnn_emb: torch.Tensor, ctx_emb: torch.Tensor
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        raw_concat = torch.cat([cnn_emb, ctx_emb], dim=1)
        gate_weights = self.modality_gate(raw_concat)  # [B, 2]

        # Modulate embeddings with residual retention so neither branch vanishes
        w_cnn = 0.5 + gate_weights[:, 0:1]
        w_ctx = 0.5 + gate_weights[:, 1:2]
        gated_fused = torch.cat([cnn_emb * w_cnn, ctx_emb * w_ctx], dim=1)

        latent = self.decision_dnn(gated_fused)
        action_logits = self.action_head(latent)
        steering = self.steering_head(latent).squeeze(-1)
        tb = self.throttle_brake_head(latent)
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
