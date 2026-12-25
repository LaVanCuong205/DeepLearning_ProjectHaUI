"""Real-time Image, Video & Webcam Inference Controller with Temporal EMA Smoothing.

Hỗ trợ đầy đủ 3 chế độ đầu vào thực tế:
1. Ảnh đơn / Thư mục ảnh (JPG, PNG, BMP)
2. Video hành trình (MP4, AVI, MOV, MKV) -> xuất video HUD + file CSV telemetry theo từng khung hình
3. Camera / Webcam thời gian thực (`cv2.VideoCapture`)

Tích hợp bộ lọc làm mượt theo thời gian (Temporal EMA Smoother) giúp góc lái,
ga, phanh và quyết định hành động ổn định, không bị rung giật khi chạy video.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import torch

from src.models.hybrid_cnn_dnn import HybridCNNDNNController
from src.preprocessing.image_processor import RoadImageProcessor
from src.training.trainer import select_device

logger = logging.getLogger("haui_autodrive")

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

ACTION_COLORS_BGR = {
    "STOP": (40, 40, 235),         # Red
    "SLOW_DOWN": (0, 195, 255),    # Amber/Yellow
    "GO_STRAIGHT": (60, 210, 60),  # Green
    "STEER_LEFT": (235, 165, 30),  # Cyan/Blue
    "STEER_RIGHT": (210, 90, 210), # Magenta
}

ACTION_VI_LABELS = {
    "STOP": "DUNG XE (STOP)",
    "SLOW_DOWN": "GIAM TOC (SLOW DOWN)",
    "GO_STRAIGHT": "DI THANG (GO STRAIGHT)",
    "STEER_LEFT": "RE TRAI (STEER LEFT)",
    "STEER_RIGHT": "RE PHAI (STEER RIGHT)",
}


class TemporalControlSmoother:
    """Exponential Moving Average (EMA) smoother for jitter-free video control."""

    def __init__(self, alpha: float = 0.35, action_names: Optional[List[str]] = None) -> None:
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self.action_names = action_names or [
            "STOP",
            "SLOW_DOWN",
            "GO_STRAIGHT",
            "STEER_LEFT",
            "STEER_RIGHT",
        ]
        self._probs: Optional[np.ndarray] = None
        self._steering: Optional[float] = None
        self._throttle: Optional[float] = None
        self._brake: Optional[float] = None

    def reset(self) -> None:
        self._probs = None
        self._steering = None
        self._throttle = None
        self._brake = None

    def update(self, prediction: Dict[str, Any]) -> Dict[str, Any]:
        """Smooth action probabilities and continuous control outputs across frames."""
        raw_probs = np.array(
            [prediction["probabilities"][name] for name in self.action_names],
            dtype=np.float32,
        )
        raw_steer = float(prediction["steering"])
        raw_thr = float(prediction["throttle"])
        raw_brk = float(prediction["brake"])

        if self._probs is None:
            self._probs = raw_probs
            self._steering = raw_steer
            self._throttle = raw_thr
            self._brake = raw_brk
        else:
            a = self.alpha
            self._probs = a * raw_probs + (1.0 - a) * self._probs
            self._steering = a * raw_steer + (1.0 - a) * float(self._steering)
            self._throttle = a * raw_thr + (1.0 - a) * float(self._throttle)
            self._brake = a * raw_brk + (1.0 - a) * float(self._brake)

        probs_sum = float(self._probs.sum())
        norm_probs = self._probs / probs_sum if probs_sum > 1e-8 else self._probs
        action_id = int(np.argmax(norm_probs))
        action_name = self.action_names[action_id]

        smoothed = dict(prediction)
        smoothed["action_id"] = action_id
        smoothed["action_name"] = action_name
        smoothed["action_label_vi"] = ACTION_VI_LABELS.get(action_name, action_name)
        smoothed["confidence"] = float(norm_probs[action_id])
        smoothed["probabilities"] = {
            name: float(p) for name, p in zip(self.action_names, norm_probs)
        }
        smoothed["steering"] = float(self._steering)
        smoothed["steering_deg"] = float(self._steering) * 45.0
        smoothed["throttle"] = float(self._throttle)
        smoothed["brake"] = float(self._brake)
        return smoothed


def _open_video_writer(
    output_path: Path, fps: float, frame_size: tuple[int, int]
) -> tuple[cv2.VideoWriter, str]:
    """Open a VideoWriter preferring H.264/avc1 (browser-playable) with mp4v fallback."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError(f"Không thể khởi tạo VideoWriter cho file: {output_path}")


class AutonomousCarController:
    """Inference wrapper supporting single images, video streams, and live webcams."""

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

        # Avoid network fetch during inference load; weights come directly from checkpoint
        load_cfg = dict(self.config)
        load_cfg["model"] = dict(self.config["model"])
        load_cfg["model"]["cnn_pretrained"] = False

        self.model = HybridCNNDNNController(load_cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    def predict_frame(
        self,
        bgr_image: np.ndarray,
        context_vector: Optional[np.ndarray] = None,
        compute_gradcam: bool = True,
    ) -> Dict[str, Any]:
        """Predict control signals and optional Grad-CAM heatmap for a single BGR frame."""
        t0 = time.perf_counter()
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

        inference_ms = (time.perf_counter() - t0) * 1000.0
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
            "steering_deg": steering * 45.0,
            "throttle": throttle,
            "brake": brake,
            "cnn_gate_weight": float(gate_w[0]),
            "dnn_gate_weight": float(gate_w[1]),
            "context_vector": ctx_np,
            "gradcam": gradcam,
            "inference_ms": inference_ms,
        }

    def render_hud(
        self,
        bgr_image: np.ndarray,
        prediction: Dict[str, Any],
        blend_gradcam: bool = False,
        fps: Optional[float] = None,
        frame_idx: Optional[int] = None,
        max_width: int = 720,
    ) -> np.ndarray:
        """Render an autonomous driving telemetry HUD onto the road image."""
        h, w = bgr_image.shape[:2]
        if w < 640:
            scale = 640.0 / max(1, w)
        elif max_width > 0 and w > max_width:
            scale = float(max_width) / float(w)
        else:
            scale = 1.0

        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        # Ensure even dimensions for H.264 / MP4 codecs
        new_w = new_w - (new_w % 2)
        new_h = new_h - (new_h % 2)
        canvas = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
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
        cv2.rectangle(canvas, (12, 12), (278, 48), badge_col, -1)
        cv2.putText(
            canvas,
            f"{action} ({prediction['confidence']*100:.1f}%)",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        meta_str = (
            f"Steer: {prediction['steering']:+.2f} ({prediction['steering_deg']:+.1f} deg) | "
            f"CNN/DNN: {prediction['cnn_gate_weight']:.2f}/{prediction['dnn_gate_weight']:.2f}"
        )
        if fps is not None:
            meta_str += f" | {fps:.1f} FPS"
        if frame_idx is not None:
            meta_str += f" | F#{frame_idx}"

        cv2.putText(
            canvas,
            meta_str,
            (14, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )

        # Throttle & Brake progress bars (top-right)
        bar_x = cw - 205
        bar_w = 115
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
        px = int(wheel_cx + (wheel_r - 3) * math.cos(angle_rad))
        py = int(wheel_cy + (wheel_r - 3) * math.sin(angle_rad))
        cv2.line(canvas, (wheel_cx, wheel_cy), (px, py), badge_col, 3, cv2.LINE_AA)
        for offset_deg in (-90.0, 90.0):
            a = angle_rad + math.radians(offset_deg)
            sx = int(wheel_cx + (wheel_r - 4) * math.cos(a))
            sy = int(wheel_cy + (wheel_r - 4) * math.sin(a))
            cv2.line(canvas, (wheel_cx, wheel_cy), (sx, sy), (210, 210, 215), 2, cv2.LINE_AA)

        return canvas

    def predict_video(
        self,
        input_video: Path,
        output_video: Path,
        output_csv: Optional[Path] = None,
        blend_gradcam: bool = False,
        use_smoothing: bool = True,
        ema_alpha: Optional[float] = None,
        max_frames: Optional[int] = None,
        frame_stride: int = 1,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Run end-to-end autonomous driving inference on a dashcam video file."""
        if not input_video.exists():
            raise FileNotFoundError(f"Không tìm thấy video đầu vào: {input_video}")

        cap = cv2.VideoCapture(str(input_video))
        if not cap.isOpened():
            raise RuntimeError(f"Không thể mở video: {input_video}")

        vid_cfg = self.config.get("video", {})
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 1.0 or src_fps > 120.0:
            src_fps = float(vid_cfg.get("default_fps", 20.0))
        out_fps = max(1.0, src_fps / max(1, frame_stride))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        max_width = int(vid_cfg.get("max_output_width", 720))
        alpha = float(ema_alpha if ema_alpha is not None else vid_cfg.get("ema_alpha", 0.35))

        smoother = TemporalControlSmoother(alpha=alpha, action_names=self.action_names)
        writer: Optional[cv2.VideoWriter] = None
        used_codec = ""
        telemetry_rows: List[Dict[str, Any]] = []
        processed = 0
        raw_idx = 0
        t_start = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_stride > 1 and (raw_idx % frame_stride != 0):
                    raw_idx += 1
                    continue

                pred = self.predict_frame(frame, compute_gradcam=blend_gradcam)
                if use_smoothing:
                    pred = smoother.update(pred)

                elapsed = max(1e-6, time.perf_counter() - t_start)
                live_fps = (processed + 1) / elapsed
                hud = self.render_hud(
                    frame,
                    pred,
                    blend_gradcam=blend_gradcam,
                    fps=live_fps,
                    frame_idx=processed + 1,
                    max_width=max_width,
                )

                if writer is None:
                    writer, used_codec = _open_video_writer(
                        output_video, out_fps, (hud.shape[1], hud.shape[0])
                    )
                writer.write(hud)

                telemetry_rows.append(
                    {
                        "frame_idx": processed,
                        "time_sec": round(raw_idx / src_fps, 3),
                        "action_name": pred["action_name"],
                        "confidence": round(float(pred["confidence"]), 4),
                        "steering": round(float(pred["steering"]), 4),
                        "steering_deg": round(float(pred["steering_deg"]), 2),
                        "throttle": round(float(pred["throttle"]), 4),
                        "brake": round(float(pred["brake"]), 4),
                        "cnn_gate": round(float(pred["cnn_gate_weight"]), 4),
                        "dnn_gate": round(float(pred["dnn_gate_weight"]), 4),
                        "inference_ms": round(float(pred["inference_ms"]), 2),
                    }
                )
                processed += 1
                raw_idx += 1

                if progress_callback is not None:
                    est_total = (
                        min(max_frames, total_frames // max(1, frame_stride))
                        if (max_frames and total_frames > 0)
                        else max(processed, total_frames // max(1, frame_stride))
                    )
                    progress_callback(processed, max(1, est_total))

                if max_frames is not None and processed >= max_frames:
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        total_sec = max(1e-6, time.perf_counter() - t_start)
        telemetry_df = pd.DataFrame(telemetry_rows)
        if output_csv is not None and len(telemetry_df) > 0:
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            telemetry_df.to_csv(output_csv, index=False, encoding="utf-8")

        avg_fps = processed / total_sec
        action_dist = (
            telemetry_df["action_name"].value_counts().to_dict()
            if len(telemetry_df) > 0
            else {}
        )
        return {
            "input_video": str(input_video),
            "output_video": str(output_video),
            "output_csv": str(output_csv) if output_csv else "",
            "codec": used_codec,
            "frames_processed": processed,
            "source_fps": round(src_fps, 2),
            "output_fps": round(out_fps, 2),
            "avg_inference_fps": round(avg_fps, 2),
            "avg_inference_ms": round(
                float(telemetry_df["inference_ms"].mean()) if len(telemetry_df) > 0 else 0.0, 2
            ),
            "action_distribution": action_dist,
            "telemetry_df": telemetry_df,
        }

    def predict_webcam(
        self,
        camera_index: int = 0,
        blend_gradcam: bool = False,
        use_smoothing: bool = True,
        ema_alpha: Optional[float] = None,
    ) -> None:
        """Run real-time autonomous driving HUD on a live webcam feed (press 'q' to quit)."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Không thể mở camera/webcam chỉ số {camera_index}.")

        alpha = float(
            ema_alpha
            if ema_alpha is not None
            else self.config.get("video", {}).get("ema_alpha", 0.35)
        )
        smoother = TemporalControlSmoother(alpha=alpha, action_names=self.action_names)
        frame_idx = 0
        logger.info("Đang chạy luồng Webcam trực tiếp (nhấn phím 'q' để thoát)...")

        try:
            while True:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                pred = self.predict_frame(frame, compute_gradcam=blend_gradcam)
                if use_smoothing:
                    pred = smoother.update(pred)
                fps = 1.0 / max(1e-6, time.perf_counter() - t0)
                frame_idx += 1
                hud = self.render_hud(
                    frame, pred, blend_gradcam=blend_gradcam, fps=fps, frame_idx=frame_idx
                )
                cv2.imshow("HaUI Autonomous Car Control (CNN + DNN) - Live Camera", hud)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
