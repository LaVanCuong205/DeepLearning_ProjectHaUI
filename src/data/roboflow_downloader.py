"""Roboflow Self-Driving Car Dataset Downloader & Importer.

Hỗ trợ tải trực tiếp bộ dữ liệu chính thức:
    https://universe.roboflow.com/roboflow-gw7yv/self-driving-car
theo 2 cách:
1. Dùng ROBOFLOW_API_KEY (tải tự động qua Roboflow Universe REST API / SDK).
2. Import từ file ZIP đã tải thủ công từ Roboflow Universe (format YOLOv8).
"""

from __future__ import annotations

import logging
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

import requests
import yaml

logger = logging.getLogger("haui_autodrive")


def validate_yolo_dataset_dir(dataset_dir: Path) -> bool:
    """Check whether dataset_dir follows Roboflow YOLOv8 directory layout."""
    data_yaml = dataset_dir / "data.yaml"
    train_imgs = dataset_dir / "train" / "images"
    train_lbls = dataset_dir / "train" / "labels"
    return (
        data_yaml.exists()
        and train_imgs.exists()
        and train_lbls.exists()
        and any(train_imgs.iterdir())
    )


def import_local_zip(zip_path: Path, target_dir: Path) -> Path:
    """Extract a Roboflow-exported YOLOv8 ZIP archive into target_dir."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file ZIP: {zip_path}")

    target_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Đang giải nén bộ dữ liệu Roboflow từ %s -> %s", zip_path, target_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    # Flatten if zip contains a single nested folder
    if not (target_dir / "data.yaml").exists():
        subdirs = [p for p in target_dir.iterdir() if p.is_dir()]
        if len(subdirs) == 1 and (subdirs[0] / "data.yaml").exists():
            nested = subdirs[0]
            for item in nested.iterdir():
                dest = target_dir / item.name
                if dest.exists():
                    if dest.is_dir():
                        shutil.rmtree(dest)
                    else:
                        dest.unlink()
                shutil.move(str(item), str(dest))
            nested.rmdir()

    if not validate_yolo_dataset_dir(target_dir):
        raise ValueError(
            f"Cấu trúc sau giải nén tại {target_dir} không đúng chuẩn Roboflow YOLOv8 "
            "(cần có data.yaml và train/images, train/labels)."
        )
    logger.info("Import bộ dữ liệu Roboflow thành công tại: %s", target_dir)
    return target_dir


def download_via_roboflow_api(
    config: Dict[str, Any],
    api_key: str,
    target_dir: Path,
) -> Path:
    """Download roboflow-gw7yv/self-driving-car via Roboflow API."""
    rf_cfg = config["roboflow"]
    workspace = rf_cfg["workspace"]
    project = rf_cfg["project"]
    version = int(rf_cfg["version"])
    export_format = rf_cfg.get("export_format", "yolov8")

    # Prefer official roboflow package if installed; fallback to direct REST API
    try:
        from roboflow import Roboflow  # type: ignore

        logger.info(
            "Đang tải dataset %s/%s (v%d, %s) qua Roboflow SDK...",
            workspace,
            project,
            version,
            export_format,
        )
        rf = Roboflow(api_key=api_key)
        ds = rf.workspace(workspace).project(project).version(version).download(
            export_format, location=str(target_dir)
        )
        return Path(ds.location)
    except ImportError:
        logger.info("Không cài sẵn gói `roboflow`, chuyển sang tải qua Roboflow REST API...")

    meta_url = (
        f"https://api.roboflow.com/{workspace}/{project}/{version}/{export_format}"
        f"?api_key={api_key}"
    )
    resp = requests.get(meta_url, timeout=60)
    resp.raise_for_status()
    payload = resp.json()

    export_info = payload.get("export", {})
    download_link = export_info.get("link")
    if not download_link:
        raise RuntimeError(
            "Roboflow API không trả về đường dẫn tải ZIP. "
            "Hãy kiểm tra lại ROBOFLOW_API_KEY hoặc phiên bản dataset."
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "roboflow_self_driving_car.zip"
    logger.info("Đang tải file ZIP từ Roboflow Universe...")
    with requests.get(download_link, stream=True, timeout=300) as r:
        r.raise_for_status()
        with zip_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    extracted = import_local_zip(zip_path, target_dir)
    zip_path.unlink(missing_ok=True)
    return extracted


def download_or_import_roboflow_dataset(
    config: Dict[str, Any],
    target_dir: Path,
    api_key: Optional[str] = None,
    local_zip: Optional[Path] = None,
) -> Path:
    """Download from Roboflow Universe or import a local ZIP archive."""
    if local_zip is not None:
        return import_local_zip(local_zip, target_dir)

    resolved_key = api_key or os.environ.get("ROBOFLOW_API_KEY")
    if resolved_key:
        return download_via_roboflow_api(config, resolved_key, target_dir)

    if validate_yolo_dataset_dir(target_dir):
        logger.info("Phát hiện bộ dữ liệu hợp lệ sẵn có tại: %s", target_dir)
        return target_dir

    raise RuntimeError(
        "Chưa tìm thấy dữ liệu Roboflow đầu vào và chưa cung cấp ROBOFLOW_API_KEY.\n"
        "Bạn có 3 cách để cung cấp dữ liệu:\n"
        "  1) Đặt biến môi trường ROBOFLOW_API_KEY hoặc truyền --api-key <KEY>\n"
        "  2) Tải file ZIP YOLOv8 tại https://universe.roboflow.com/roboflow-gw7yv/self-driving-car "
        "và chạy: python main.py --mode download --local-zip <path_to_zip>\n"
        "  3) Chạy chế độ sinh dữ liệu mô phỏng chuẩn Roboflow 11 lớp: "
        "python main.py --mode synthetic"
    )


def load_class_names(dataset_dir: Path, fallback_classes: list[str]) -> list[str]:
    """Read class names from Roboflow data.yaml if present."""
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        return fallback_classes
    with data_yaml.open("r", encoding="utf-8") as f:
        meta = yaml.safe_load(f) or {}
    names = meta.get("names")
    if isinstance(names, list) and names:
        return [str(n) for n in names]
    if isinstance(names, dict) and names:
        return [str(names[k]) for k in sorted(names.keys(), key=int)]
    return fallback_classes
