"""Unified CLI Entry Point - HaUI Autonomous Car Control (CNN + DNN).

Ví dụ chạy toàn bộ quy trình khoa học từ đầu đến cuối:
    python main.py --mode all --synthetic
Hoặc chạy với dữ liệu tải từ Roboflow Universe:
    python main.py --mode download --api-key YOUR_ROBOFLOW_API_KEY
    python main.py --mode prepare
    python main.py --mode train
    python main.py --mode evaluate
    python main.py --mode predict --input data/sample --gradcam
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _run_script(script_rel: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(PROJECT_ROOT / script_rel), *extra_args]
    print(f"\n>>> Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HaUI Deep Learning Project: Điều khiển ô tô tự hành bằng mạng CNN kết hợp DNN"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "real-streams",
            "download",
            "synthetic",
            "prepare",
            "train",
            "evaluate",
            "predict",
            "demo",
            "all",
        ],
        help="Chế độ thực thi của hệ thống",
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--api-key", type=str, default=None, help="Roboflow API key")
    parser.add_argument("--local-zip", type=str, default=None, help="File ZIP tải từ Roboflow Universe")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epochs huấn luyện")
    parser.add_argument("--max-samples", type=int, default=None, help="Giới hạn số ảnh mỗi tập khi prepare")
    parser.add_argument("--input", type=str, default="data/sample", help="Ảnh, thư mục, Video (.mp4/.avi) hoặc 'webcam' cho --mode predict")
    parser.add_argument("--gradcam", action="store_true", help="Bật hiển thị bản đồ Grad-CAM khi predict")
    parser.add_argument("--max-frames", type=int, default=None, help="Giới hạn số khung hình khi dự đoán video")
    parser.add_argument("--stride", type=int, default=1, help="Bước nhảy khung hình khi dự đoán video")
    parser.add_argument("--real-streams", action="store_true", help="Dùng dữ liệu thực tế đa luồng BDD100K+KITTI+LISA trong --mode all")
    parser.add_argument("--synthetic", action="store_true", help="Dùng dữ liệu mô phỏng chuẩn Roboflow trong --mode all")
    args = parser.parse_args()

    cfg_args = ["--config", args.config]

    if args.mode == "real-streams":
        _run_script("scripts/download_dataset.py", [*cfg_args, "--real-streams"])

    elif args.mode == "synthetic":
        _run_script("scripts/download_dataset.py", [*cfg_args, "--synthetic"])

    elif args.mode == "download":
        extra = [*cfg_args]
        if args.api_key:
            extra.extend(["--api-key", args.api_key])
        if args.local_zip:
            extra.extend(["--local-zip", args.local_zip])
        _run_script("scripts/download_dataset.py", extra)

    elif args.mode == "prepare":
        extra = [*cfg_args]
        if args.max_samples:
            extra.extend(["--max-samples", str(args.max_samples)])
        _run_script("scripts/prepare_data.py", extra)

    elif args.mode == "train":
        extra = [*cfg_args]
        if args.epochs:
            extra.extend(["--epochs", str(args.epochs)])
        _run_script("scripts/train.py", extra)

    elif args.mode == "evaluate":
        _run_script("scripts/evaluate.py", cfg_args)

    elif args.mode == "predict":
        extra = [*cfg_args, "--input", args.input, "--stride", str(args.stride)]
        if args.gradcam:
            extra.append("--gradcam")
        if args.max_frames:
            extra.extend(["--max-frames", str(args.max_frames)])
        _run_script("scripts/predict.py", extra)

    elif args.mode == "demo":
        cmd = [sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "app/streamlit_app.py")]
        print(f"\n>>> Launching Streamlit Web Demo: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=str(PROJECT_ROOT))

    elif args.mode == "all":
        dl_args = [*cfg_args]
        if args.real_streams:
            dl_args.append("--real-streams")
        elif args.synthetic:
            dl_args.append("--synthetic")
        elif args.local_zip:
            dl_args.extend(["--local-zip", args.local_zip])
        elif args.api_key:
            dl_args.extend(["--api-key", args.api_key])
        _run_script("scripts/download_dataset.py", dl_args)

        prep_args = [*cfg_args]
        if args.max_samples:
            prep_args.extend(["--max-samples", str(args.max_samples)])
        _run_script("scripts/prepare_data.py", prep_args)

        train_args = [*cfg_args]
        if args.epochs:
            train_args.extend(["--epochs", str(args.epochs)])
        _run_script("scripts/train.py", train_args)

        _run_script("scripts/evaluate.py", cfg_args)
        _run_script("scripts/predict.py", [*cfg_args, "--input", args.input, "--gradcam"])


if __name__ == "__main__":
    main()
