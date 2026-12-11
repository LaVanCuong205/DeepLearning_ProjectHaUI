"""Standalone script to download Roboflow dataset or generate synthetic YOLO dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.multistream_ingestor import ingest_real_world_multistream_dataset
from src.data.roboflow_downloader import download_or_import_roboflow_dataset
from src.data.synthetic_generator import generate_synthetic_roboflow_dataset
from src.utils import load_config, resolve_path, set_seed, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tải dữ liệu giao thông thực tế đa luồng, Roboflow, hoặc sinh dữ liệu mô phỏng."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--api-key", type=str, default=None, help="Roboflow API key")
    parser.add_argument("--local-zip", type=str, default=None, help="Đường dẫn file ZIP tải từ Roboflow")
    parser.add_argument(
        "--real-streams",
        action="store_true",
        help="Tải dữ liệu giao thông THỰC TẾ đa luồng từ BDD100K + KITTI + LISA Traffic Lights",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Sinh bộ dữ liệu mô phỏng chuẩn định dạng Roboflow YOLOv8 11 lớp",
    )
    args = parser.parse_args()

    logger = setup_logger()
    config = load_config(args.config)
    set_seed(int(config["project"]["seed"]))

    raw_dir = resolve_path(config["paths"]["raw_data_dir"])
    sample_dir = resolve_path(config["paths"]["sample_data_dir"])

    if args.real_streams:
        ingest_real_world_multistream_dataset(config, raw_dir, clean_target=True)
    elif args.synthetic:
        generate_synthetic_roboflow_dataset(config, raw_dir, sample_dir=sample_dir)
    else:
        local_zip = Path(args.local_zip) if args.local_zip else None
        download_or_import_roboflow_dataset(
            config, raw_dir, api_key=args.api_key, local_zip=local_zip
        )
    logger.info("Hoàn tất bước chuẩn bị dữ liệu thô.")


if __name__ == "__main__":
    main()
