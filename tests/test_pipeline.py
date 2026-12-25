"""Unit and integration tests for the HaUI Hybrid CNN + DNN Autonomous Driving pipeline."""

from __future__ import annotations

import cv2  # noqa: F401 - ensure OpenCV DLL initializes before PyTorch on Windows
import numpy as np
import torch

from src.data.label_generator import extract_context_and_control_targets
from src.models.hybrid_cnn_dnn import HybridCNNDNNController
from src.preprocessing.image_processor import CONTEXT_FEATURE_NAMES, RoadImageProcessor
from src.training.losses import MultiTaskControlLoss
from src.utils import load_config


def test_image_processor_shapes_and_ranges() -> None:
    config = load_config("configs/config.yaml")
    processor = RoadImageProcessor(config)
    dummy_bgr = np.random.randint(0, 256, size=(240, 320, 3), dtype=np.uint8)

    cnn_tensor = processor.preprocess_for_cnn(dummy_bgr)
    assert cnn_tensor.shape == (3, 128, 128)
    assert cnn_tensor.dtype == np.float32
    assert float(cnn_tensor.min()) >= -3.1 and float(cnn_tensor.max()) <= 3.1

    ctx = processor.estimate_context_from_image_only(dummy_bgr)
    assert ctx.shape == (len(CONTEXT_FEATURE_NAMES),)
    assert np.all(np.isfinite(ctx))


def test_expert_policy_safety_rules() -> None:
    lane_zero = {
        "lane_offset": 0.0,
        "lane_curvature": 0.0,
        "edge_density_left": 0.1,
        "edge_density_center": 0.1,
        "edge_density_right": 0.1,
    }
    # Red traffic light must always trigger STOP with full brake and 0 throttle
    red_det = [
        {
            "class_id": 6,
            "class_name": "trafficLight-Red",
            "xc": 0.5,
            "yc": 0.2,
            "w": 0.05,
            "h": 0.12,
            "y_bot": 0.26,
            "area": 0.006,
        }
    ]
    _, action, _, throttle, brake = extract_context_and_control_targets(red_det, lane_zero)
    assert action == 0  # STOP
    assert throttle == 0.0
    assert brake >= 0.8

    # Clear road with green light must trigger GO_STRAIGHT
    green_det = [
        {
            "class_id": 4,
            "class_name": "trafficLight-Green",
            "xc": 0.5,
            "yc": 0.2,
            "w": 0.05,
            "h": 0.12,
            "y_bot": 0.26,
            "area": 0.006,
        }
    ]
    _, action_g, _, throttle_g, brake_g = extract_context_and_control_targets(green_det, lane_zero)
    assert action_g == 2  # GO_STRAIGHT
    assert throttle_g > 0.5
    assert brake_g == 0.0


def test_hybrid_cnn_dnn_forward_backward_and_gradcam() -> None:
    config = load_config("configs/config.yaml")
    config["model"]["cnn_pretrained"] = False
    model = HybridCNNDNNController(config)
    criterion = MultiTaskControlLoss(config)

    batch_size = 4
    images = torch.randn(batch_size, 3, 128, 128)
    contexts = torch.randn(batch_size, 18)
    actions = torch.randint(0, 5, (batch_size,))
    controls = torch.stack(
        [
            torch.empty(batch_size).uniform_(-1, 1),
            torch.empty(batch_size).uniform_(0, 1),
            torch.empty(batch_size).uniform_(0, 1),
        ],
        dim=1,
    )

    outputs = model(images, contexts)
    assert outputs["action_logits"].shape == (batch_size, 5)
    assert outputs["controls"].shape == (batch_size, 3)
    assert outputs["gate_weights"].shape == (batch_size, 2)
    assert float(outputs["steering"].detach().min()) >= -1.0 and float(outputs["steering"].detach().max()) <= 1.0
    assert float(outputs["throttle"].detach().min()) >= 0.0 and float(outputs["throttle"].detach().max()) <= 1.0
    assert float(outputs["brake"].detach().min()) >= 0.0 and float(outputs["brake"].detach().max()) <= 1.0

    losses = criterion(outputs, actions, controls)
    losses["total"].backward()

    # Ensure gradients reach both CNN and Context DNN branches
    cnn_grad_norm = sum(
        p.grad.abs().sum().item()
        for p in model.cnn_backbone.parameters()
        if p.grad is not None
    )
    dnn_grad_norm = sum(
        p.grad.abs().sum().item()
        for p in model.context_dnn.parameters()
        if p.grad is not None
    )
    assert cnn_grad_norm > 0.0
    assert dnn_grad_norm > 0.0

    # Verify Grad-CAM map
    cam = model.compute_gradcam(images[:1], contexts[:1], output_size=(120, 160))
    assert cam.shape == (120, 160)
    assert float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0


def test_temporal_ema_smoother_reduces_jitter() -> None:
    from src.inference.controller import TemporalControlSmoother

    smoother = TemporalControlSmoother(alpha=0.35)
    p1 = {
        "action_id": 2,
        "action_name": "GO_STRAIGHT",
        "confidence": 0.9,
        "probabilities": {
            "STOP": 0.02,
            "SLOW_DOWN": 0.03,
            "GO_STRAIGHT": 0.90,
            "STEER_LEFT": 0.03,
            "STEER_RIGHT": 0.02,
        },
        "steering": 0.0,
        "steering_deg": 0.0,
        "throttle": 0.8,
        "brake": 0.0,
    }
    p2 = dict(p1, steering=0.8, throttle=0.2, brake=0.6)
    out1 = smoother.update(p1)
    out2 = smoother.update(p2)
    assert out1["steering"] == 0.0
    # Smoothed steering should move gently (0.35 * 0.8 = 0.28), preventing abrupt jump
    assert 0.25 <= out2["steering"] <= 0.31
    assert 0.15 <= out2["brake"] <= 0.25
