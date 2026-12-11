"""Standalone inference script for single road image or directory of images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.controller import AutonomousCarController
from src.utils import load_config, resolve_path, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dự đoán lệnh điều khiển ô tô từ ảnh mặt đường và xuất ảnh HUD."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--input", type=str, required=True, help="Ảnh hoặc thư mục ảnh đầu vào")
    parser.add_argument("--output-dir", type=str, default=None, help="Thư mục lưu ảnh HUD kết quả")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--gradcam", action="store_true", help="Phủ bản đồ nhiệt Grad-CAM lên ảnh HUD")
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

    in_path = Path(args.input)
    if in_path.is_dir():
        img_files = sorted(
            [p for p in in_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        )
    elif in_path.exists():
        img_files = [in_path]
    else:
        raise FileNotFoundError(f"Không tìm thấy đường dẫn đầu vào: {in_path}")

    for img_path in img_files:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        pred = controller.predict_frame(bgr, compute_gradcam=args.gradcam)
        hud = controller.render_hud(bgr, pred, blend_gradcam=args.gradcam)
        out_file = out_dir / f"hud_{img_path.stem}.jpg"
        cv2.imwrite(str(out_file), hud)
        logger.info(
            "%s -> Action=%s (%.1f%%) | Steer=%+.3f (%+.1f deg) | Thr=%.2f | Brk=%.2f | Saved: %s",
            img_path.name,
            pred["action_name"],
            pred["confidence"] * 100.0,
            pred["steering"],
            pred["steering_deg"],
            pred["throttle"],
            pred["brake"],
            out_file,
        )


if __name__ == "__main__":
    main()
