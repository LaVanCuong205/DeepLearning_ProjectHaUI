"""Standalone script to extract OpenCV features & control labels from YOLO dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.label_generator import build_control_datasets
from src.utils import load_config, resolve_path, set_seed, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tiền xử lý ảnh OpenCV và sinh nhãn điều khiển ô tô từ dữ liệu Roboflow."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--max-samples", type=int, default=None, help="Giới hạn số ảnh mỗi tập (tùy chọn)")
    args = parser.parse_args()

    setup_logger()
    config = load_config(args.config)
    set_seed(int(config["project"]["seed"]))

    raw_dir = resolve_path(config["paths"]["raw_data_dir"])
    processed_dir = resolve_path(config["paths"]["processed_data_dir"])
    sample_dir = resolve_path(config["paths"]["sample_data_dir"])
    build_control_datasets(
        config,
        raw_dir,
        processed_dir,
        max_samples_per_split=args.max_samples,
        sample_dir=sample_dir,
    )


if __name__ == "__main__":
    main()
