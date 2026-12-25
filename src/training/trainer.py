"""PyTorch Trainer for Hybrid CNN + DNN Autonomous Car Control Model."""

from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.models.hybrid_cnn_dnn import HybridCNNDNNController
from src.training.losses import MultiTaskControlLoss

logger = logging.getLogger("haui_autodrive")


def select_device(device_pref: str = "auto") -> torch.device:
    """Resolve PyTorch computation device."""
    pref = device_pref.lower()
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class HybridTrainer:
    """End-to-end training & validation manager with early stopping and history logging."""

    def __init__(
        self,
        model: HybridCNNDNNController,
        config: Dict[str, Any],
        class_weights: Optional[torch.Tensor] = None,
        checkpoint_dir: Path = Path("outputs/checkpoints"),
        log_dir: Path = Path("outputs/logs"),
    ) -> None:
        self.config = config
        self.device = select_device(config.get("project", {}).get("device", "auto"))
        self.model = model.to(self.device)
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        cw = class_weights.to(self.device) if class_weights is not None else None
        self.criterion = MultiTaskControlLoss(config, class_weights=cw)

        t_cfg = config["training"]
        self.epochs = int(t_cfg.get("epochs", 20))
        self.lr = float(t_cfg.get("learning_rate", 8e-4))
        self.cnn_lr_scale = float(t_cfg.get("cnn_lr_scale", 0.35))
        self.dnn_lr_scale = float(t_cfg.get("dnn_lr_scale", 1.5))
        self.weight_decay = float(t_cfg.get("weight_decay", 2e-4))
        self.grad_clip_norm = float(t_cfg.get("grad_clip_norm", 2.0))
        self.patience = int(t_cfg.get("early_stopping_patience", 7))

        # Differential learning rates: gentle fine-tuning on pretrained CNN, faster learning on DNN heads
        cnn_params = [
            p for p in self.model.cnn_backbone.parameters() if p.requires_grad
        ]
        dnn_params = [
            p for p in self.model.context_dnn.parameters() if p.requires_grad
        ] + [
            p for p in self.model.fusion_dnn.parameters() if p.requires_grad
        ]
        param_groups = []
        if cnn_params:
            param_groups.append({"params": cnn_params, "lr": self.lr * self.cnn_lr_scale})
        if dnn_params:
            param_groups.append({"params": dnn_params, "lr": self.lr * self.dnn_lr_scale})

        self.optimizer = torch.optim.AdamW(
            param_groups, lr=self.lr, weight_decay=self.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, self.epochs), eta_min=self.lr * 0.02
        )

    def _run_epoch(self, loader: DataLoader, is_train: bool) -> Dict[str, float]:
        self.model.train(is_train)
        running = {
            "total": 0.0,
            "classification": 0.0,
            "steering": 0.0,
            "throttle": 0.0,
            "brake": 0.0,
        }
        all_preds: List[int] = []
        all_targets: List[int] = []
        steer_abs_errors: List[float] = []
        n_samples = 0

        context_mgr = torch.enable_grad() if is_train else torch.no_grad()
        with context_mgr:
            for images, contexts, actions, controls in loader:
                images = images.to(self.device)
                contexts = contexts.to(self.device)
                actions = actions.to(self.device)
                controls = controls.to(self.device)

                if is_train:
                    self.optimizer.zero_grad(set_to_none=True)

                outputs = self.model(images, contexts)
                losses = self.criterion(outputs, actions, controls)

                if is_train:
                    losses["total"].backward()
                    if self.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.grad_clip_norm
                        )
                    self.optimizer.step()

                bs = images.size(0)
                n_samples += bs
                for k in running:
                    running[k] += float(losses[k].item()) * bs

                preds = torch.argmax(outputs["action_logits"], dim=1).detach().cpu().numpy()
                all_preds.extend(preds.tolist())
                all_targets.extend(actions.detach().cpu().numpy().tolist())

                s_err = torch.abs(outputs["steering"] - controls[:, 0]).detach().cpu().numpy()
                steer_abs_errors.extend(s_err.tolist())

        denom = max(1, n_samples)
        metrics = {f"loss_{k}": v / denom for k, v in running.items()}
        metrics["accuracy"] = float(accuracy_score(all_targets, all_preds))
        metrics["macro_f1"] = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
        metrics["steering_mae"] = float(np.mean(steer_abs_errors)) if steer_abs_errors else 0.0
        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        epochs_override: Optional[int] = None,
        resume_checkpoint: Optional[Path] = None,
        lr_override: Optional[float] = None,
        prior_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Train model and save best checkpoint + full training history."""
        num_epochs = int(epochs_override) if epochs_override is not None else self.epochs
        if lr_override is not None:
            for pg in self.optimizer.param_groups:
                pg["lr"] = float(lr_override)
            self.lr = float(lr_override)

        if epochs_override is not None or lr_override is not None:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(1, num_epochs), eta_min=self.lr * 0.05
            )

        best_val_loss = float("inf")
        best_epoch = 0
        start_epoch_offset = 0
        history: List[Dict[str, Any]] = list(prior_history) if prior_history else []
        best_ckpt_path = self.checkpoint_dir / "best_model.pt"
        last_ckpt_path = self.checkpoint_dir / "last_model.pt"

        if resume_checkpoint is not None and resume_checkpoint.exists():
            ckpt_in = torch.load(resume_checkpoint, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt_in["model_state_dict"])
            start_epoch_offset = int(ckpt_in.get("epoch", 0))
            if best_ckpt_path.exists():
                b_ckpt = torch.load(best_ckpt_path, map_location=self.device, weights_only=False)
                best_val_loss = float(b_ckpt.get("val_metrics", {}).get("loss_total", float("inf")))
                best_epoch = int(b_ckpt.get("epoch", 0))
            logger.info(
                "Tiếp tục huấn luyện từ checkpoint %s (epoch %d | best_val_loss=%.4f @ epoch %d)",
                resume_checkpoint.name,
                start_epoch_offset,
                best_val_loss,
                best_epoch,
            )

        param_stats = self.model.count_parameters()
        logger.info("Thiết bị huấn luyện: %s", self.device)
        logger.info(
            "Tổng số tham số: %s (CNN: %s | Context DNN: %s | Fusion DNN: %s)",
            f"{param_stats['total_trainable']:,}",
            f"{param_stats['cnn_backbone']:,}",
            f"{param_stats['context_dnn']:,}",
            f"{param_stats['fusion_control_dnn']:,}",
        )

        no_improve_count = 0
        history_csv = self.log_dir / "training_history.csv"
        history_json = self.log_dir / "training_history.json"

        t0 = time.time()
        for local_ep in range(1, num_epochs + 1):
            epoch = start_epoch_offset + local_ep
            ep_start = time.time()
            train_m = self._run_epoch(train_loader, is_train=True)
            val_m = self._run_epoch(valid_loader, is_train=False)
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            self.scheduler.step()
            ep_sec = time.time() - ep_start

            row = {
                "epoch": epoch,
                "lr": current_lr,
                "epoch_time_sec": round(ep_sec, 2),
                **{f"train_{k}": v for k, v in train_m.items()},
                **{f"val_{k}": v for k, v in val_m.items()},
            }
            history.append(row)
            pd.DataFrame(history).to_csv(history_csv, index=False, encoding="utf-8")

            logger.info(
                "Epoch %02d/%02d | TrLoss %.4f (Acc %.2f%%, SteerMAE %.4f) | "
                "ValLoss %.4f (Acc %.2f%%, F1 %.3f, SteerMAE %.4f) | %.1fs",
                epoch,
                start_epoch_offset + num_epochs,
                train_m["loss_total"],
                train_m["accuracy"] * 100.0,
                train_m["steering_mae"],
                val_m["loss_total"],
                val_m["accuracy"] * 100.0,
                val_m["macro_f1"],
                val_m["steering_mae"],
                ep_sec,
            )

            ckpt_payload = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "config": self.config,
                "val_metrics": val_m,
                "param_stats": param_stats,
            }
            torch.save(ckpt_payload, last_ckpt_path)

            if val_m["loss_total"] < best_val_loss:
                best_val_loss = val_m["loss_total"]
                best_epoch = epoch
                no_improve_count = 0
                torch.save(ckpt_payload, best_ckpt_path)
            else:
                no_improve_count += 1
                if no_improve_count >= self.patience:
                    logger.info(
                        "Early stopping kích hoạt tại epoch %d (best epoch: %d, val_loss: %.4f).",
                        epoch,
                        best_epoch,
                        best_val_loss,
                    )
                    break

            gc.collect()

        total_sec = time.time() - t0
        history_df = pd.DataFrame(history)
        history_df.to_csv(history_csv, index=False, encoding="utf-8")
        with history_json.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "total_train_time_sec": round(total_sec, 2),
                    "param_stats": param_stats,
                    "history": history,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        logger.info(
            "Huấn luyện hoàn tất sau %.1fs | Best Epoch: %d | Best Val Loss: %.4f | Model: %s",
            total_sec,
            best_epoch,
            best_val_loss,
            best_ckpt_path,
        )
        return {
            "best_checkpoint": str(best_ckpt_path),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "history_csv": str(history_csv),
            "history": history,
        }
