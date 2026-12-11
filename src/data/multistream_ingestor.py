"""Multi-Stream Real-World Autonomous Driving Data Ingestor.

Thu thập và hợp nhất dữ liệu ảnh camera hành trình THỰC TẾ từ 3 luồng công khai
trên không gian mạng (Hugging Face Hub Datasets Server) về chung chuẩn 11 lớp
Roboflow YOLOv8 (`roboflow-gw7yv/self-driving-car`):

1. Stream 1 — BDD100K (UC Berkeley, USA): `dronefreak/BDD100K`
   Ảnh đô thị, cao tốc, nhiều điều kiện thời tiết & ngày/đêm, kèm màu đèn giao thông.
2. Stream 2 — KITTI Vision Benchmark (Karlsruhe, Germany): `dronefreak/KITTI`
   Ảnh đường phố châu Âu thực tế (ô tô, xe tải, người đi bộ, người đi xe đạp).
3. Stream 3 — LISA Traffic Lights (UC San Diego, USA): `dronefreak/LISA-Traffic-Lights`
   Ảnh ngã tư ngày/đêm thực tế với đầy đủ 6 trạng thái đèn giao thông
   (go, stop, warning, goLeft, stopLeft, warningLeft).
"""

from __future__ import annotations

import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import yaml
from tqdm import tqdm

from src.data.synthetic_generator import CLASS_TO_ID, ROBOFLOW_11_CLASSES

logger = logging.getLogger("haui_autodrive")

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"


def _map_bdd100k_object(category: str, tl_color: str) -> Optional[str]:
    """Map BDD100K object category + traffic_light_color -> Roboflow 11-class name."""
    cat = (category or "").strip().lower()
    col = (tl_color or "").strip().lower()

    if cat == "traffic light":
        if col == "red":
            return "trafficLight-Red"
        if col == "yellow":
            return "trafficLight-Yellow"
        if col == "green":
            return "trafficLight-Green"
        return "trafficLight"
    if cat in {"car", "other vehicle"}:
        return "car"
    if cat in {"truck", "bus", "train", "trailer"}:
        return "truck"
    if cat in {"pedestrian", "person", "other person"}:
        return "pedestrian"
    if cat in {"rider", "bike", "bicycle", "motor", "motorcycle"}:
        return "biker"
    return None


def _map_kitti_object(category: str) -> Optional[str]:
    """Map KITTI 2D object category -> Roboflow 11-class name."""
    cat = (category or "").strip().lower()
    if cat in {"car", "van"}:
        return "car"
    if cat in {"truck", "tram"}:
        return "truck"
    if cat in {"pedestrian", "person_sitting"}:
        return "pedestrian"
    if cat in {"cyclist"}:
        return "biker"
    return None


def _map_lisa_object(category: str) -> Optional[str]:
    """Map LISA Traffic Lights category -> Roboflow 11-class name."""
    cat = (category or "").strip().lower()
    mapping = {
        "go": "trafficLight-Green",
        "goleft": "trafficLight-GreenLeft",
        "goforward": "trafficLight-Green",
        "stop": "trafficLight-Red",
        "stopleft": "trafficLight-RedLeft",
        "warning": "trafficLight-Yellow",
        "warningleft": "trafficLight-YellowLeft",
    }
    return mapping.get(cat, "trafficLight")


def _coco_bbox_to_yolo(
    bbox: List[float], img_w: int, img_h: int, cls_name: str
) -> Optional[Tuple[int, float, float, float, float]]:
    """Convert pixel COCO [x, y, w, h] to normalized YOLO [cls_id, xc, yc, w, h]."""
    if len(bbox) < 4 or img_w <= 0 or img_h <= 0:
        return None
    x, y, bw, bh = [float(v) for v in bbox[:4]]
    if bw <= 1.0 or bh <= 1.0:
        return None
    x1 = max(0.0, min(float(img_w - 1), x))
    y1 = max(0.0, min(float(img_h - 1), y))
    x2 = max(x1 + 1.0, min(float(img_w), x + bw))
    y2 = max(y1 + 1.0, min(float(img_h), y + bh))
    xc = ((x1 + x2) / 2.0) / img_w
    yc = ((y1 + y2) / 2.0) / img_h
    nw = (x2 - x1) / img_w
    nh = (y2 - y1) / img_h
    if nw <= 0.002 or nh <= 0.002:
        return None
    return CLASS_TO_ID[cls_name], xc, yc, nw, nh


def _extract_yolo_boxes(stream_name: str, row: Dict[str, Any]) -> List[Tuple[int, float, float, float, float]]:
    """Extract Roboflow-11 YOLO bounding boxes from one Hugging Face row."""
    img_info = row.get("image", {})
    w = int(img_info.get("width", 0))
    h = int(img_info.get("height", 0))
    objs = row.get("objects", {}) or {}
    bboxes = objs.get("bbox", []) or []
    cats = objs.get("category", []) or []
    tl_colors = objs.get("traffic_light_color", []) or []

    yolo_boxes: List[Tuple[int, float, float, float, float]] = []
    for i, bbox in enumerate(bboxes):
        cat = cats[i] if i < len(cats) else ""
        if stream_name == "bdd100k":
            col = tl_colors[i] if i < len(tl_colors) else "none"
            cls_name = _map_bdd100k_object(cat, col)
        elif stream_name == "kitti":
            cls_name = _map_kitti_object(cat)
        elif stream_name == "lisa":
            cls_name = _map_lisa_object(cat)
        else:
            cls_name = None

        if cls_name is None:
            continue
        box = _coco_bbox_to_yolo(bbox, w, h, cls_name)
        if box is not None:
            yolo_boxes.append(box)
    return yolo_boxes


def _fetch_hf_rows_strided(
    dataset_id: str,
    hf_split: str,
    target_count: int,
    total_available: int,
    page_size: int = 50,
) -> List[Dict[str, Any]]:
    """Fetch rows distributed across the dataset using strided offsets for scene diversity."""
    num_pages = max(1, (target_count + page_size - 1) // page_size)
    max_start = max(0, total_available - page_size)
    if num_pages == 1 or max_start == 0:
        offsets = [0]
    else:
        offsets = [int(round(i * max_start / (num_pages - 1))) for i in range(num_pages)]

    collected: List[Dict[str, Any]] = []
    seen_indices: set[int] = set()
    session = requests.Session()

    for off in offsets:
        length = min(page_size, max(1, total_available - off))
        try:
            resp = session.get(
                HF_ROWS_URL,
                params={
                    "dataset": dataset_id,
                    "config": "default",
                    "split": hf_split,
                    "offset": off,
                    "length": length,
                },
                timeout=30,
            )
            resp.raise_for_status()
            rows = resp.json().get("rows", [])
            for item in rows:
                ridx = int(item.get("row_idx", -1))
                if ridx in seen_indices:
                    continue
                seen_indices.add(ridx)
                collected.append(item["row"])
                if len(collected) >= target_count:
                    return collected
        except Exception as exc:
            logger.warning("Bỏ qua trang offset=%d của %s (%s): %s", off, dataset_id, hf_split, exc)
    return collected


def _download_and_save_one(
    task: Dict[str, Any], max_width: int = 640
) -> Optional[Dict[str, Any]]:
    """Download one real-world dashcam image from Hugging Face CDN and save JPEG + YOLO txt."""
    url = task["img_url"]
    img_out: Path = task["img_out"]
    lbl_out: Path = task["lbl_out"]
    boxes = task["boxes"]

    try:
        resp = requests.get(url, timeout=25)
        resp.raise_for_status()
        arr = np.frombuffer(resp.content, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None

        h, w = bgr.shape[:2]
        if max_width > 0 and w > max_width:
            scale = max_width / float(w)
            bgr = cv2.resize(bgr, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)

        cv2.imwrite(str(img_out), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        with lbl_out.open("w", encoding="utf-8") as f:
            for cls_id, xc, yc, bw, bh in boxes:
                f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        return {
            "stream": task["stream"],
            "split": task["split"],
            "image": str(img_out.name),
            "num_boxes": len(boxes),
            "meta": task.get("meta", {}),
        }
    except Exception:
        return None


def ingest_real_world_multistream_dataset(
    config: Dict[str, Any],
    target_dir: Path,
    clean_target: bool = True,
    max_workers: int = 12,
) -> Path:
    """Download and unify 3 real-world online driving datasets into Roboflow YOLOv8 layout."""
    ms_cfg = config.get("real_multistream", {})
    max_width = int(ms_cfg.get("max_image_width", 640))

    # Stream definitions: (short_name, hf_dataset_id, split_plan)
    # Each split_plan maps target_split -> (hf_split, count, total_available_approx)
    streams_spec = [
        (
            "bdd100k",
            "dronefreak/BDD100K",
            {
                "train": ("train", int(ms_cfg.get("bdd100k_train", 360)), 70000),
                "valid": ("validation", int(ms_cfg.get("bdd100k_valid", 80)), 10000),
                "test": ("validation", int(ms_cfg.get("bdd100k_test", 80)), 10000),
            },
        ),
        (
            "kitti",
            "dronefreak/KITTI",
            {
                "train": ("train", int(ms_cfg.get("kitti_train", 360)), 3712),
                "valid": ("validation", int(ms_cfg.get("kitti_valid", 80)), 3769),
                "test": ("validation", int(ms_cfg.get("kitti_test", 80)), 3769),
            },
        ),
        (
            "lisa",
            "dronefreak/LISA-Traffic-Lights",
            {
                "train": ("train", int(ms_cfg.get("lisa_train", 360)), 17081),
                "valid": ("validation", int(ms_cfg.get("lisa_valid", 80)), 3454),
                "test": ("test", int(ms_cfg.get("lisa_test", 80)), 22481),
            },
        ),
    ]

    if clean_target and target_dir.exists():
        logger.info("Đang làm sạch thư mục dữ liệu cũ tại %s trước khi nạp dữ liệu thực tế...", target_dir)
        shutil.rmtree(target_dir)

    for sp in ("train", "valid", "test"):
        (target_dir / sp / "images").mkdir(parents=True, exist_ok=True)
        (target_dir / sp / "labels").mkdir(parents=True, exist_ok=True)

    download_tasks: List[Dict[str, Any]] = []
    stream_sources: Dict[str, str] = {}

    for stream_name, hf_id, split_plan in streams_spec:
        stream_sources[stream_name] = f"https://huggingface.co/datasets/{hf_id}"
        # Handle when valid and test draw from same HF split (e.g. KITTI/BDD100K val): split cleanly!
        same_val_test = split_plan["valid"][0] == split_plan["test"][0]

        for target_split in ("train", "valid", "test"):
            if target_split == "test" and same_val_test:
                continue

            hf_split, count, total_avail = split_plan[target_split]
            fetch_n = count + split_plan["test"][1] if (target_split == "valid" and same_val_test) else count
            logger.info(
                "Đang truy vấn metadata luồng thực tế [%s] (%s | split=%s | %d mẫu)...",
                stream_name.upper(),
                hf_id,
                hf_split,
                fetch_n,
            )
            rows = _fetch_hf_rows_strided(hf_id, hf_split, fetch_n, total_avail)

            for idx, row in enumerate(rows):
                assigned_split = target_split
                if target_split == "valid" and same_val_test and idx >= count:
                    assigned_split = "test"

                img_info = row.get("image", {}) or {}
                img_url = img_info.get("src")
                if not img_url:
                    continue

                boxes = _extract_yolo_boxes(stream_name, row)
                stem = f"{stream_name}_{assigned_split}_{idx:05d}"
                meta = {
                    "weather": row.get("weather", ""),
                    "scene": row.get("scene", ""),
                    "timeofday": row.get("timeofday", row.get("time_of_day", "")),
                }
                download_tasks.append(
                    {
                        "stream": stream_name,
                        "split": assigned_split,
                        "img_url": img_url,
                        "img_out": target_dir / assigned_split / "images" / f"{stem}.jpg",
                        "lbl_out": target_dir / assigned_split / "labels" / f"{stem}.txt",
                        "boxes": boxes,
                        "meta": meta,
                    }
                )

    logger.info(
        "Tổng số ảnh thực tế cần tải đa luồng (%d luồng song song): %d ảnh",
        max_workers,
        len(download_tasks),
    )

    saved_records: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_and_save_one, t, max_width) for t in download_tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading real streams", ncols=92):
            rec = fut.result()
            if rec is not None:
                saved_records.append(rec)

    # Aggregate statistics per stream & split
    stats: Dict[str, Dict[str, int]] = {}
    for rec in saved_records:
        st_name = rec["stream"]
        sp_name = rec["split"]
        stats.setdefault(st_name, {"train": 0, "valid": 0, "test": 0, "total": 0})
        stats[st_name][sp_name] += 1
        stats[st_name]["total"] += 1

    data_yaml = {
        "path": str(target_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(ROBOFLOW_11_CLASSES),
        "names": ROBOFLOW_11_CLASSES,
        "source": "Real-World Multi-Stream Fusion (BDD100K + KITTI + LISA Traffic Lights) -> Roboflow 11-class schema",
        "stream_urls": stream_sources,
    }
    with (target_dir / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)

    manifest = {
        "total_images_saved": len(saved_records),
        "streams": stream_sources,
        "counts_by_stream": stats,
    }
    with (target_dir / "multistream_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("Hoàn tất tải dữ liệu thực tế đa luồng: %d ảnh | Chi tiết: %s", len(saved_records), stats)
    return target_dir
