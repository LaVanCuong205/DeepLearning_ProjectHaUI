"""Multi-Task Loss Function for Joint Classification and Continuous Vehicle Control."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn


class MultiTaskControlLoss(nn.Module):
    """Weighted Multi-Task Loss combining discrete action CE and continuous control regression.

    L_total = w_cls * CE(action) + w_steer * SmoothL1(steering)
              + w_thr * MSE(throttle) + w_brk * MSE(brake)
    """

    def __init__(
        self,
        config: Dict[str, Any],
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        lw = config.get("training", {}).get("loss_weights", {})
        self.w_cls = float(lw.get("classification", 1.0))
        self.w_steer = float(lw.get("steering", 2.5))
        self.w_throttle = float(lw.get("throttle", 1.0))
        self.w_brake = float(lw.get("brake", 1.2))

        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
        self.steer_loss = nn.SmoothL1Loss(beta=0.1)
        self.mse_loss = nn.MSELoss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_actions: torch.Tensor,
        target_controls: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        loss_cls = self.ce_loss(outputs["action_logits"], target_actions)
        loss_steer = self.steer_loss(outputs["steering"], target_controls[:, 0])
        loss_throttle = self.mse_loss(outputs["throttle"], target_controls[:, 1])
        loss_brake = self.mse_loss(outputs["brake"], target_controls[:, 2])

        # Regularize modality gate towards balanced CNN <-> DNN utilization (prevents shortcut collapse)
        gate_w = outputs["gate_weights"]
        loss_gate_balance = torch.mean((gate_w[:, 0] - 0.5) ** 2)

        total = (
            self.w_cls * loss_cls
            + self.w_steer * loss_steer
            + self.w_throttle * loss_throttle
            + self.w_brake * loss_brake
            + 0.40 * loss_gate_balance
        )
        return {
            "total": total,
            "classification": loss_cls,
            "steering": loss_steer,
            "throttle": loss_throttle,
            "brake": loss_brake,
        }
