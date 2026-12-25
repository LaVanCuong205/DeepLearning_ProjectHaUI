"""PyTorch Dataset and DataLoader with Physics-Consistent Data Augmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.label_generator import ACTION_STEER_LEFT, ACTION_STEER_RIGHT
from src.preprocessing.image_processor import CONTEXT_FEATURE_NAMES, RoadImageProcessor

# Indices in CONTEXT_FEATURE_NAMES that swap/flip when horizontally mirroring an image
_IDX_TL_GREEN_LEFT = CONTEXT_FEATURE_NAMES.index("tl_green_left")
_IDX_TL_RED_LEFT = CONTEXT_FEATURE_NAMES.index("tl_red_left")
_IDX_LEFT_PROX = CONTEXT_FEATURE_NAMES.index("left_obstacle_prox")
_IDX_RIGHT_PROX = CONTEXT_FEATURE_NAMES.index("right_obstacle_prox")
_IDX_LEFT_CLEAR = CONTEXT_FEATURE_NAMES.index("left_clearance")
_IDX_RIGHT_CLEAR = CONTEXT_FEATURE_NAMES.index("right_clearance")
_IDX_LANE_OFFSET = CONTEXT_FEATURE_NAMES.index("lane_offset")
_IDX_LANE_CURV = CONTEXT_FEATURE_NAMES.index("lane_curvature")
_IDX_EDGE_LEFT = CONTEXT_FEATURE_NAMES.index("edge_density_left")
_IDX_EDGE_RIGHT = CONTEXT_FEATURE_NAMES.index("edge_density_right")


class AutonomousDrivingDataset(Dataset):
    """Multi-modal PyTorch Dataset yielding (image_tensor, context_tensor, action, controls)."""

    def __init__(
        self,
        csv_path: Path,
        config: Dict[str, Any],
        is_train: bool = False,
    ) -> None:
        if not csv_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file CSV dữ liệu: {csv_path}")
        self.df = pd.read_csv(csv_path)
        self.processor = RoadImageProcessor(config)
        self.is_train = is_train

        aug_cfg = config.get("training", {}).get("augmentation", {})
        self.hflip_prob = float(aug_cfg.get("horizontal_flip_prob", 0.5))
        self.brightness_jitter = float(aug_cfg.get("brightness_jitter", 0.20))
        self.contrast_jitter = float(aug_cfg.get("contrast_jitter", 0.15))
        self.noise_std = float(aug_cfg.get("noise_std", 0.02))

        self.context_matrix = self.df[CONTEXT_FEATURE_NAMES].to_numpy(dtype=np.float32)
        self.action_ids = self.df["action_id"].to_numpy(dtype=np.int64)
        self.controls = self.df[["steering", "throttle", "brake"]].to_numpy(dtype=np.float32)
        self.image_paths = self.df["image_path"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.df)

    def _augment_bgr(self, bgr: np.ndarray) -> np.ndarray:
        """Apply realistic photometric augmentation (brightness & contrast variation)."""
        alpha = 1.0 + np.random.uniform(-self.contrast_jitter, self.contrast_jitter)
        beta = np.random.uniform(-self.brightness_jitter, self.brightness_jitter) * 120.0
        aug = cv2.convertScaleAbs(bgr, alpha=alpha, beta=beta)
        return aug

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        bgr = cv2.imread(img_path)
        if bgr is None:
            raise RuntimeError(f"Không thể đọc ảnh: {img_path}")

        ctx = self.context_matrix[idx].copy()
        action = int(self.action_ids[idx])
        ctrl = self.controls[idx].copy()  # [steering, throttle, brake]

        if self.is_train:
            # Physics-consistent horizontal flip (skip if directional left-turn arrow exists)
            has_left_arrow = (ctx[_IDX_TL_GREEN_LEFT] > 0.5) or (ctx[_IDX_TL_RED_LEFT] > 0.5)
            if (not has_left_arrow) and (np.random.rand() < self.hflip_prob):
                bgr = cv2.flip(bgr, 1)
                ctrl[0] = -ctrl[0]  # mirror steering angle
                if action == ACTION_STEER_LEFT:
                    action = ACTION_STEER_RIGHT
                elif action == ACTION_STEER_RIGHT:
                    action = ACTION_STEER_LEFT

                ctx[_IDX_LEFT_PROX], ctx[_IDX_RIGHT_PROX] = (
                    ctx[_IDX_RIGHT_PROX],
                    ctx[_IDX_LEFT_PROX],
                )
                ctx[_IDX_LEFT_CLEAR], ctx[_IDX_RIGHT_CLEAR] = (
                    ctx[_IDX_RIGHT_CLEAR],
                    ctx[_IDX_LEFT_CLEAR],
                )
                ctx[_IDX_EDGE_LEFT], ctx[_IDX_EDGE_RIGHT] = (
                    ctx[_IDX_EDGE_RIGHT],
                    ctx[_IDX_EDGE_LEFT],
                )
                ctx[_IDX_LANE_OFFSET] = -ctx[_IDX_LANE_OFFSET]
                ctx[_IDX_LANE_CURV] = -ctx[_IDX_LANE_CURV]

            bgr = self._augment_bgr(bgr)

        img_chw = self.processor.preprocess_for_cnn(bgr)

        if self.is_train:
            if self.noise_std > 0:
                clip_lim = 3.0 if self.processor.normalize_mode == "imagenet" else 1.0
                img_chw = np.clip(
                    img_chw + np.random.normal(0.0, self.noise_std, size=img_chw.shape).astype(np.float32),
                    -clip_lim,
                    clip_lim,
                )
            # Light modality dropout (12%) keeps CNN visually active without corrupting
            # small real-world traffic-light cues (e.g., LISA/BDD100K intersections)
            p_mod = np.random.rand()
            if p_mod < 0.06:
                ctx = self.processor.estimate_context_from_image_only(bgr)
            elif p_mod < 0.12:
                ctx[:13] = 0.0
            ctx = ctx + np.random.normal(0.0, 0.015, size=ctx.shape).astype(np.float32)

        return (
            torch.from_numpy(img_chw),
            torch.from_numpy(ctx),
            torch.tensor(action, dtype=torch.long),
            torch.from_numpy(ctrl),
        )

    def compute_class_weights(self, num_classes: int) -> torch.Tensor:
        """Compute square-root smoothed inverse-frequency weights for CrossEntropyLoss."""
        counts = np.bincount(self.action_ids, minlength=num_classes).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        weights = np.sqrt(counts.sum() / (num_classes * counts))
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(
    config: Dict[str, Any], processed_dir: Path
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """Create train, valid, and test DataLoaders along with class weights."""
    train_cfg = config["training"]
    batch_size = int(train_cfg.get("batch_size", 32))
    num_workers = int(train_cfg.get("num_workers", 0))
    num_actions = int(config["control"]["num_actions"])

    train_ds = AutonomousDrivingDataset(processed_dir / "train_control.csv", config, is_train=True)
    valid_ds = AutonomousDrivingDataset(processed_dir / "valid_control.csv", config, is_train=False)
    test_ds = AutonomousDrivingDataset(processed_dir / "test_control.csv", config, is_train=False)

    class_weights = train_ds.compute_class_weights(num_actions)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, valid_loader, test_loader, class_weights
