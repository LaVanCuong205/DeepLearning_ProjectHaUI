"""Unified Inference Script for Image, Image Folder, Video (MP4/AVI/MOV), and Webcam."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.controller import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    AutonomousCarController,
)
from src.utils import load_config, resolve_path, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dự đoán lệnh điều khiển ô tô từ Ảnh, Thư mục, Video (.mp4/.avi) hoặc Webcam."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Ảnh, thư mục, file Video (.mp4/.avi/.mov), hoặc 'webcam' / '0' để mở camera trực tiếp",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Thư mục lưu kết quả HUD")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--gradcam", action="store_true", help="Phủ bản đồ nhiệt Grad-CAM lên HUD")
    parser.add_argument("--no-smooth", action="store_true", help="Tắt bộ lọc làm mượt EMA cho video")
    parser.add_argument("--ema-alpha", type=float, default=None, help="Hệ số làm mượt EMA (0..1)")
    parser.add_argument("--max-frames", type=int, default=None, help="Giới hạn số frame xử lý cho video")
    parser.add_argument("--stride", type=int, default=1, help="Bước nhảy khung hình video (mặc định 1)")
    args = parser.parse_args()

    logger = setup_logger()
    config = load_config(args.config)
    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else resolve_path(config["paths"]["checkpoint_dir"]) / "best_model.pt"
    )
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else resolve_path(config["paths"]["prediction_dir"])
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    controller = AutonomousCarController(ckpt_path, device_pref=config["project"]["device"])

    # 1. Live Webcam mode
    if args.input.lower() == "webcam" or args.input.isdigit():
        cam_idx = 0 if args.input.lower() == "webcam" else int(args.input)
        controller.predict_webcam(
            camera_index=cam_idx,
            blend_gradcam=args.gradcam,
            use_smoothing=not args.no_smooth,
            ema_alpha=args.ema_alpha,
        )
        return

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn đầu vào: {in_path}")

    # 2. Single Video file mode
    if in_path.is_file() and in_path.suffix.lower() in VIDEO_EXTENSIONS:
        out_vid = out_dir / f"hud_{in_path.stem}.mp4"
        out_csv = out_dir / f"hud_{in_path.stem}_telemetry.csv"
        logger.info("Đang xử lý Video hành trình: %s -> %s", in_path.name, out_vid)
        summary = controller.predict_video(
            input_video=in_path,
            output_video=out_vid,
            output_csv=out_csv,
            blend_gradcam=args.gradcam,
            use_smoothing=not args.no_smooth,
            ema_alpha=args.ema_alpha,
            max_frames=args.max_frames,
            frame_stride=max(1, args.stride),
        )
        logger.info(
            "Hoàn tất Video | Frames: %d | Tốc độ: %.1f FPS (%.1f ms/frame) | Codec: %s | Hành động: %s",
            summary["frames_processed"],
            summary["avg_inference_fps"],
            summary["avg_inference_ms"],
            summary["codec"],
            summary["action_distribution"],
        )
        logger.info("Video HUD: %s | Telemetry CSV: %s", out_vid, out_csv)
        return

    # 3. Single Image or Directory (supports mixed images + videos inside folder)
    if in_path.is_dir():
        img_files = sorted([p for p in in_path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
        vid_files = sorted([p for p in in_path.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS])
    else:
        img_files = [in_path] if in_path.suffix.lower() in IMAGE_EXTENSIONS else []
        vid_files = []

    for img_path in img_files:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        pred = controller.predict_frame(bgr, compute_gradcam=args.gradcam)
        hud = controller.render_hud(bgr, pred, blend_gradcam=args.gradcam)
        out_file = out_dir / f"hud_{img_path.stem}.jpg"
        cv2.imwrite(str(out_file), hud)
        logger.info(
            "%s -> Action=%s (%.1f%%) | Steer=%+.3f (%+.1f deg) | Thr=%.2f | Brk=%.2f | %.1f ms | Saved: %s",
            img_path.name,
            pred["action_name"],
            pred["confidence"] * 100.0,
            pred["steering"],
            pred["steering_deg"],
            pred["throttle"],
            pred["brake"],
            pred["inference_ms"],
            out_file,
        )

    for vid_path in vid_files:
        out_vid = out_dir / f"hud_{vid_path.stem}.mp4"
        out_csv = out_dir / f"hud_{vid_path.stem}_telemetry.csv"
        summary = controller.predict_video(
            input_video=vid_path,
            output_video=out_vid,
            output_csv=out_csv,
            blend_gradcam=args.gradcam,
            use_smoothing=not args.no_smooth,
            ema_alpha=args.ema_alpha,
            max_frames=args.max_frames,
            frame_stride=max(1, args.stride),
        )
        logger.info(
            "Video %s -> %d frames | %.1f FPS | Saved: %s",
            vid_path.name,
            summary["frames_processed"],
            summary["avg_inference_fps"],
            out_vid,
        )


if __name__ == "__main__":
    main()
