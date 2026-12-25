"""Multi-Task Focal + SmoothL1 Loss for Joint Classification and Continuous Vehicle Control."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskControlLoss(nn.Module):
    """Focal-Weighted Multi-Task Loss (v2).

    L_total = w_cls * FocalCE(action) + w_steer * SmoothL1(steering)
              + w_thr * SmoothL1(throttle) + w_brk * SmoothL1(brake)
              + w_gate * E[(g_cnn - 0.5)^2]
    """

    def __init__(
        self,
        config: Dict[str, Any],
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        t_cfg = config.get("training", {})
        lw = t_cfg.get("loss_weights", {})
        self.w_cls = float(lw.get("classification", 1.0))
        self.w_steer = float(lw.get("steering", 2.5))
        self.w_throttle = float(lw.get("throttle", 1.0))
        self.w_brake = float(lw.get("brake", 1.2))
        self.w_gate = float(lw.get("gate_balance", 0.35))
        self.focal_gamma = float(t_cfg.get("focal_gamma", 1.5))
        self.label_smoothing = float(t_cfg.get("label_smoothing", 0.05))
        self.register_buffer(
            "class_weights", class_weights if class_weights is not None else None
        )

        self.steer_loss = nn.SmoothL1Loss(beta=0.08)
        self.tb_loss = nn.SmoothL1Loss(beta=0.08)

    def _focal_ce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_per_sample = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        if self.focal_gamma > 0.0:
            probs = F.softmax(logits, dim=-1)
            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
            focal_factor = (1.0 - pt) ** self.focal_gamma
            return torch.mean(focal_factor * ce_per_sample)
        return torch.mean(ce_per_sample)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_actions: torch.Tensor,
        target_controls: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        loss_cls = self._focal_ce(outputs["action_logits"], target_actions)
        loss_steer = self.steer_loss(outputs["steering"], target_controls[:, 0])
        loss_throttle = self.tb_loss(outputs["throttle"], target_controls[:, 1])
        loss_brake = self.tb_loss(outputs["brake"], target_controls[:, 2])

        gate_w = outputs["gate_weights"]
        loss_gate_balance = torch.mean((gate_w[:, 0] - 0.5) ** 2)

        total = (
            self.w_cls * loss_cls
            + self.w_steer * loss_steer
            + self.w_throttle * loss_throttle
            + self.w_brake * loss_brake
            + self.w_gate * loss_gate_balance
        )
        return {
            "total": total,
            "classification": loss_cls,
            "steering": loss_steer,
            "throttle": loss_throttle,
            "brake": loss_brake,
        }
