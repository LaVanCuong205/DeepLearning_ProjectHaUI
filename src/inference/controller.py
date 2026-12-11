"""Real-time Inference & Autonomous Driving HUD Controller.

Thực hiện dự đoán lệnh điều khiển ô tô từ ảnh camera hành trình:
- Tiền xử lý OpenCV (CLAHE, ROI, YUV, Canny + Hough lane analysis)
- Chạy mô hình lai CNN + DNN
- Tính bản đồ giải thích Grad-CAM
- Vẽ giao diện HUD trực quan (vô-lăng xoay theo góc lái, thanh ga/phanh, nhãn hành động)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch

from src.models.hybrid_cnn_dnn import HybridCNNDNNController
from src.preprocessing.image_processor import RoadImageProcessor
from src.training.trainer import select_device

ACTION_COLORS_BGR = {
    "STOP": (40, 40, 235),        # Red
    "SLOW_DOWN": (0, 195, 255),   # Amber/Yellow
    "GO_STRAIGHT": (60, 210, 60), # Green
    "STEER_LEFT": (235, 165, 30), # Cyan/Blue
    "STEER_RIGHT": (210, 90, 210),# Magenta
}

ACTION_VI_LABELS = {
    "STOP": "DUNG XE (STOP)",
    "SLOW_DOWN": "GIAM TOC (SLOW DOWN)",
    "GO_STRAIGHT": "DI THANG (GO STRAIGHT)",
    "STEER_LEFT": "RE TRAI (STEER LEFT)",
    "STEER_RIGHT": "RE PHAI (STEER RIGHT)",
}


class AutonomousCarController:
    """Inference wrapper for trained HybridCNNDNNController checkpoint."""

    def __init__(self, checkpoint_path: Path, device_pref: str = "auto") -> None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint mô hình tại: {checkpoint_path}. "
                "Hãy chạy huấn luyện trước (`python main.py --mode train`)."
            )
        self.device = select_device(device_pref)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.config: Dict[str, Any] = ckpt["config"]
        self.action_names = self.config["control"]["action_names"]
        self.processor = RoadImageProcessor(self.config)

        self.model = HybridCNNDNNController(self.config).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    def predict_frame(
        self,
        bgr_image: np.ndarray,
        context_vector: Optional[np.ndarray] = None,
        compute_gradcam: bool = True,
    ) -> Dict[str, Any]:
        """Predict control signals and optional Grad-CAM heatmap for a BGR frame."""
        img_chw = self.processor.preprocess_for_cnn(bgr_image)
        if context_vector is None:
            ctx_np = self.processor.estimate_context_from_image_only(bgr_image)
        else:
            ctx_np = np.asarray(context_vector, dtype=np.float32)

        img_t = torch.from_numpy(img_chw).unsqueeze(0).to(self.device)
        ctx_t = torch.from_numpy(ctx_np).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img_t, ctx_t)
            probs = torch.softmax(outputs["action_logits"], dim=1)[0].cpu().numpy()
            action_id = int(np.argmax(probs))
            steering = float(outputs["steering"][0].item())
            throttle = float(outputs["throttle"][0].item())
            brake = float(outputs["brake"][0].item())
            gate_w = outputs["gate_weights"][0].cpu().numpy()

        gradcam = None
        if compute_gradcam:
            h, w = bgr_image.shape[:2]
            gradcam = self.model.compute_gradcam(
                img_t, ctx_t, target_class=action_id, output_size=(h, w)
            )

        action_name = self.action_names[action_id]
        return {
            "action_id": action_id,
            "action_name": action_name,
            "action_label_vi": ACTION_VI_LABELS.get(action_name, action_name),
            "confidence": float(probs[action_id]),
            "probabilities": {
                name: float(p) for name, p in zip(self.action_names, probs)
            },
            "steering": steering,
            "steering_deg": steering * 45.0,  # map [-1, 1] -> [-45 deg, +45 deg]
            "throttle": throttle,
            "brake": brake,
            "cnn_gate_weight": float(gate_w[0]),
            "dnn_gate_weight": float(gate_w[1]),
            "context_vector": ctx_np,
            "gradcam": gradcam,
        }

    def render_hud(
        self,
        bgr_image: np.ndarray,
        prediction: Dict[str, Any],
        blend_gradcam: bool = False,
    ) -> np.ndarray:
        """Render an autonomous driving telemetry HUD onto the road image."""
        # Upscale small frames for crisp HUD text rendering
        h, w = bgr_image.shape[:2]
        scale = max(1.0, 640.0 / max(1, w))
        canvas = cv2.resize(
            bgr_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC
        )
        canvas, _ = self.processor.render_lane_overlay(canvas)

        if blend_gradcam and prediction.get("gradcam") is not None:
            cam = cv2.resize(
                prediction["gradcam"], (canvas.shape[1], canvas.shape[0])
            )
            heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
            canvas = cv2.addWeighted(canvas, 0.72, heatmap, 0.28, 0)

        ch, cw = canvas.shape[:2]
        action = prediction["action_name"]
        badge_col = ACTION_COLORS_BGR.get(action, (200, 200, 200))

        # Top translucent telemetry bar
        panel_h = 84
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (cw, panel_h), (20, 24, 32), -1)
        canvas = cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0)

        # Action badge
        cv2.rectangle(canvas, (12, 12), (275, 48), badge_col, -1)
        cv2.putText(
            canvas,
            f"{action} ({prediction['confidence']*100:.1f}%)",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Steer: {prediction['steering']:+.2f} ({prediction['steering_deg']:+.1f} deg) | "
            f"Gate CNN/DNN: {prediction['cnn_gate_weight']:.2f}/{prediction['dnn_gate_weight']:.2f}",
            (14, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )

        # Throttle & Brake progress bars (top-right)
        bar_x = cw - 205
        bar_w = 115
        # Throttle
        cv2.putText(canvas, "THR", (bar_x - 38, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 255, 180), 1)
        cv2.rectangle(canvas, (bar_x, 16), (bar_x + bar_w, 30), (65, 70, 80), -1)
        cv2.rectangle(
            canvas,
            (bar_x, 16),
            (bar_x + int(bar_w * np.clip(prediction["throttle"], 0, 1)), 30),
            (60, 220, 75),
            -1,
        )
        cv2.putText(
            canvas,
            f"{prediction['throttle']*100:4.0f}%",
            (bar_x + bar_w + 6, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (230, 230, 230),
            1,
        )

        # Brake
        cv2.putText(canvas, "BRK", (bar_x - 38, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 255), 1)
        cv2.rectangle(canvas, (bar_x, 40), (bar_x + bar_w, 54), (65, 70, 80), -1)
        cv2.rectangle(
            canvas,
            (bar_x, 40),
            (bar_x + int(bar_w * np.clip(prediction["brake"], 0, 1)), 54),
            (50, 60, 240),
            -1,
        )
        cv2.putText(
            canvas,
            f"{prediction['brake']*100:4.0f}%",
            (bar_x + bar_w + 6, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (230, 230, 230),
            1,
        )

        # Dynamic Steering Wheel graphic at bottom-center
        wheel_cx, wheel_cy, wheel_r = cw // 2, ch - 46, 30
        cv2.circle(canvas, (wheel_cx, wheel_cy), wheel_r + 4, (20, 24, 32), -1)
        cv2.circle(canvas, (wheel_cx, wheel_cy), wheel_r, (235, 235, 240), 3, cv2.LINE_AA)
        cv2.circle(canvas, (wheel_cx, wheel_cy), 5, badge_col, -1)

        angle_rad = math.radians(prediction["steering"] * 75.0 - 90.0)
        # Top pointer spoke
        px = int(wheel_cx + (wheel_r - 3) * math.cos(angle_rad))
        py = int(wheel_cy + (wheel_r - 3) * math.sin(angle_rad))
        cv2.line(canvas, (wheel_cx, wheel_cy), (px, py), badge_col, 3, cv2.LINE_AA)
        # Horizontal crossbar spokes
        for offset_deg in (-90.0, 90.0):
            a = angle_rad + math.radians(offset_deg)
            sx = int(wheel_cx + (wheel_r - 4) * math.cos(a))
            sy = int(wheel_cy + (wheel_r - 4) * math.sin(a))
            cv2.line(canvas, (wheel_cx, wheel_cy), (sx, sy), (210, 210, 215), 2, cv2.LINE_AA)

        return canvas
