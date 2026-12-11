"""Comprehensive Evaluation Suite for Hybrid CNN + DNN Autonomous Car Control."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from torch.utils.data import DataLoader

from src.models.hybrid_cnn_dnn import HybridCNNDNNController

logger = logging.getLogger("haui_autodrive")


def evaluate_model(
    model: HybridCNNDNNController,
    data_loader: DataLoader,
    device: torch.device,
    action_names: List[str],
    output_json_path: Path | None = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate classification & continuous control performance on a DataLoader."""
    model.eval()
    model.to(device)

    y_true_cls: List[int] = []
    y_pred_cls: List[int] = []
    y_true_ctrl: List[np.ndarray] = []
    y_pred_ctrl: List[np.ndarray] = []
    gate_list: List[np.ndarray] = []

    with torch.no_grad():
        for images, contexts, actions, controls in data_loader:
            images = images.to(device)
            contexts = contexts.to(device)
            outputs = model(images, contexts)

            preds = torch.argmax(outputs["action_logits"], dim=1).cpu().numpy()
            y_pred_cls.extend(preds.tolist())
            y_true_cls.extend(actions.numpy().tolist())
            y_true_ctrl.append(controls.numpy())
            y_pred_ctrl.append(outputs["controls"].cpu().numpy())
            gate_list.append(outputs["gate_weights"].cpu().numpy())

    y_true_cls_arr = np.array(y_true_cls, dtype=np.int64)
    y_pred_cls_arr = np.array(y_pred_cls, dtype=np.int64)
    y_true_ctrl_arr = np.concatenate(y_true_ctrl, axis=0)
    y_pred_ctrl_arr = np.concatenate(y_pred_ctrl, axis=0)
    gates_arr = np.concatenate(gate_list, axis=0)

    labels_idx = list(range(len(action_names)))
    acc = float(accuracy_score(y_true_cls_arr, y_pred_cls_arr))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_cls_arr, y_pred_cls_arr, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true_cls_arr, y_pred_cls_arr, labels=labels_idx)
    cls_report = classification_report(
        y_true_cls_arr,
        y_pred_cls_arr,
        labels=labels_idx,
        target_names=action_names,
        output_dict=True,
        zero_division=0,
    )

    steer_true, steer_pred = y_true_ctrl_arr[:, 0], y_pred_ctrl_arr[:, 0]
    thr_true, thr_pred = y_true_ctrl_arr[:, 1], y_pred_ctrl_arr[:, 1]
    brk_true, brk_pred = y_true_ctrl_arr[:, 2], y_pred_ctrl_arr[:, 2]

    report: Dict[str, Any] = {
        "num_samples": int(len(y_true_cls_arr)),
        "classification": {
            "accuracy": round(acc, 5),
            "macro_precision": round(float(prec_macro), 5),
            "macro_recall": round(float(rec_macro), 5),
            "macro_f1": round(float(f1_macro), 5),
            "confusion_matrix": cm.tolist(),
            "per_class": cls_report,
        },
        "regression": {
            "steering_mae": round(float(mean_absolute_error(steer_true, steer_pred)), 5),
            "steering_rmse": round(float(np.sqrt(mean_squared_error(steer_true, steer_pred))), 5),
            "steering_r2": round(float(r2_score(steer_true, steer_pred)), 5),
            "throttle_mae": round(float(mean_absolute_error(thr_true, thr_pred)), 5),
            "throttle_rmse": round(float(np.sqrt(mean_squared_error(thr_true, thr_pred))), 5),
            "brake_mae": round(float(mean_absolute_error(brk_true, brk_pred)), 5),
            "brake_rmse": round(float(np.sqrt(mean_squared_error(brk_true, brk_pred))), 5),
        },
        "modality_fusion": {
            "mean_cnn_gate_weight": round(float(gates_arr[:, 0].mean()), 4),
            "mean_dnn_context_gate_weight": round(float(gates_arr[:, 1].mean()), 4),
        },
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        with output_json_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info("Đã lưu báo cáo đánh giá tại: %s", output_json_path)

    raw_arrays = {
        "y_true_cls": y_true_cls_arr,
        "y_pred_cls": y_pred_cls_arr,
        "y_true_ctrl": y_true_ctrl_arr,
        "y_pred_ctrl": y_pred_ctrl_arr,
        "confusion_matrix": cm,
    }
    return report, raw_arrays
