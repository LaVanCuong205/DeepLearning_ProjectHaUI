"""Expert Policy Control Label Generator from Roboflow Self-Driving Car Dataset.

Chuyển đổi bộ dữ liệu nhận diện đối tượng giao thông Roboflow (11 lớp YOLO)
kết hợp phân tích làn đường OpenCV thành tập dữ liệu điều khiển ô tô tự hành:
- Đầu vào nhánh CNN: Ảnh mặt đường đã tiền xử lý (CLAHE + ROI + YUV).
- Đầu vào nhánh DNN: Vector 18 đặc trưng ngữ cảnh giao thông & hình học làn đường.
- Nhãn đầu ra đa nhiệm (Multi-Task):
    1. Hành động rời rạc (5 lớp): STOP, SLOW_DOWN, GO_STRAIGHT, STEER_LEFT, STEER_RIGHT
    2. Tín hiệu điều khiển liên tục: steering [-1, 1], throttle [0, 1], brake [0, 1]
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.data.roboflow_downloader import load_class_names
from src.preprocessing.image_processor import CONTEXT_FEATURE_NAMES, RoadImageProcessor

logger = logging.getLogger("haui_autodrive")

ACTION_STOP = 0
ACTION_SLOW_DOWN = 1
ACTION_GO_STRAIGHT = 2
ACTION_STEER_LEFT = 3
ACTION_STEER_RIGHT = 4


def _parse_yolo_label_file(label_path: Path, class_names: List[str]) -> List[Dict[str, Any]]:
    """Parse a YOLO txt annotation file into structured bounding boxes."""
    detections: List[Dict[str, Any]] = []
    if not label_path.exists():
        return detections
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = [float(v) for v in parts[1:5]]
            cls_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"class_{cls_id}"
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "xc": xc,
                    "yc": yc,
                    "w": bw,
                    "h": bh,
                    "y_bot": min(1.0, yc + 0.5 * bh),
                    "area": bw * bh,
                }
            )
    return detections


def extract_context_and_control_targets(
    detections: List[Dict[str, Any]],
    lane_metrics: Dict[str, Any],
) -> Tuple[Dict[str, float], int, float, float, float]:
    """Compute 18-dim context features and expert driving control targets."""
    tl_red = 0.0
    tl_yellow = 0.0
    tl_green = 0.0
    tl_green_left = 0.0
    tl_red_left = 0.0

    center_prox = 0.0
    left_prox = 0.0
    right_prox = 0.0
    ped_danger = 0.0
    vehicle_count = 0

    for det in detections:
        name = det["class_name"].lower()
        xc = det["xc"]
        y_bot = det["y_bot"]
        area = det["area"]

        # Proximity score combines vertical closeness (bottom y) and apparent box size
        prox = float(np.clip(0.55 * max(0.0, (y_bot - 0.35) / 0.65) + 0.45 * min(1.0, np.sqrt(area) * 2.3), 0.0, 1.0))

        if "trafficlight" in name:
            if "redleft" in name:
                tl_red_left = 1.0
                tl_red = 1.0
            elif "red" in name:
                tl_red = 1.0
            elif "yellow" in name:
                tl_yellow = 1.0
            elif "greenleft" in name:
                tl_green_left = 1.0
                tl_green = 1.0
            elif "green" in name:
                tl_green = 1.0
        elif "pedestrian" in name or "biker" in name:
            vehicle_count += 1
            if 0.25 <= xc <= 0.75:
                ped_danger = max(ped_danger, min(1.0, prox * 1.15))
            if xc < 0.36:
                left_prox = max(left_prox, prox)
            elif xc > 0.64:
                right_prox = max(right_prox, prox)
            else:
                center_prox = max(center_prox, prox)
        elif "car" in name or "truck" in name:
            vehicle_count += 1
            # Ignore tiny far-margin parked vehicles on real urban streets
            if (xc < 0.10 or xc > 0.90) and area < 0.015:
                continue
            if xc < 0.37:
                left_prox = max(left_prox, prox)
            elif xc > 0.63:
                right_prox = max(right_prox, prox)
            else:
                center_prox = max(center_prox, prox)

    vehicle_count_norm = float(np.clip(vehicle_count / 8.0, 0.0, 1.0))
    center_blocked = 1.0 if center_prox >= 0.68 else 0.0
    left_clearance = float(np.clip(1.0 - left_prox, 0.0, 1.0))
    right_clearance = float(np.clip(1.0 - right_prox, 0.0, 1.0))

    lane_offset = float(lane_metrics["lane_offset"])
    lane_curvature = float(lane_metrics["lane_curvature"])
    edge_left = float(lane_metrics["edge_density_left"])
    edge_center = float(lane_metrics["edge_density_center"])
    edge_right = float(lane_metrics["edge_density_right"])

    # --- Expert Safety & Motion Control Policy ---
    # Base lane-keeping steering from OpenCV lane offset & curvature
    base_steer = float(np.clip(0.45 * lane_curvature + 0.35 * lane_offset, -0.75, 0.75))

    # 1. Emergency / Red Light / Close Pedestrian or Imminent Collision -> STOP
    if tl_red > 0.5 or ped_danger >= 0.62 or center_prox >= 0.78:
        action = ACTION_STOP
        steering = float(np.clip(base_steer * 0.25, -0.25, 0.25))
        throttle = 0.0
        brake = float(np.clip(0.82 + 0.18 * max(tl_red, ped_danger, center_prox), 0.80, 1.0))

    # 2. Yellow light, moderate pedestrian caution, or dense traffic ahead -> SLOW_DOWN
    elif (
        tl_yellow > 0.5
        or ped_danger >= 0.38
        or (center_prox >= 0.45 and vehicle_count_norm >= 0.35)
        or (center_prox >= 0.48 and left_clearance < 0.60 and right_clearance < 0.60)
    ):
        action = ACTION_SLOW_DOWN
        steering = float(np.clip(base_steer * 0.5, -0.35, 0.35))
        throttle = float(np.clip(0.24 * (1.0 - max(center_prox, ped_danger)), 0.05, 0.30))
        brake = float(np.clip(0.35 + 0.40 * max(tl_yellow * 0.7, center_prox, ped_danger), 0.30, 0.78))

    # 3. Green-Left arrow or significant right obstacle / strong left curve -> STEER_LEFT
    elif tl_green_left > 0.5 or (right_prox >= 0.48 and left_clearance > right_clearance + 0.12):
        action = ACTION_STEER_LEFT
        avoid_strength = max(right_prox, 0.55 if tl_green_left > 0.5 else 0.0)
        steering = float(np.clip(-0.35 - 0.50 * avoid_strength + 0.20 * base_steer, -1.0, -0.22))
        throttle = float(np.clip(0.58 - 0.22 * center_prox, 0.30, 0.68))
        brake = float(np.clip(0.10 * center_prox, 0.0, 0.20))

    # 4. Significant left obstacle / strong right curve -> STEER_RIGHT
    elif left_prox >= 0.48 and right_clearance > left_clearance + 0.12:
        action = ACTION_STEER_RIGHT
        steering = float(np.clip(0.35 + 0.50 * left_prox + 0.20 * base_steer, 0.22, 1.0))
        throttle = float(np.clip(0.58 - 0.22 * center_prox, 0.30, 0.68))
        brake = float(np.clip(0.10 * center_prox, 0.0, 0.20))

    # 5. Moderate center obstacle with clear left or right escape lane -> Steer to clearer side
    elif center_prox >= 0.48:
        if left_clearance >= right_clearance:
            action = ACTION_STEER_LEFT
            steering = float(np.clip(-0.42 - 0.35 * center_prox, -0.95, -0.25))
        else:
            action = ACTION_STEER_RIGHT
            steering = float(np.clip(0.42 + 0.35 * center_prox, 0.25, 0.95))
        throttle = 0.38
        brake = 0.20

    # 6. Curved lane following without blocking obstacles
    elif base_steer <= -0.24:
        action = ACTION_STEER_LEFT
        steering = float(np.clip(base_steer, -0.90, -0.22))
        throttle = 0.62
        brake = 0.05
    elif base_steer >= 0.24:
        action = ACTION_STEER_RIGHT
        steering = float(np.clip(base_steer, 0.22, 0.90))
        throttle = 0.62
        brake = 0.05

    # 7. Clear road / Green light -> GO_STRAIGHT
    else:
        action = ACTION_GO_STRAIGHT
        steering = float(np.clip(base_steer * 0.65, -0.18, 0.18))
        throttle = float(np.clip(0.82 - 0.25 * center_prox + 0.10 * tl_green, 0.55, 0.95))
        brake = 0.0

    context = {
        "tl_red": tl_red,
        "tl_yellow": tl_yellow,
        "tl_green": tl_green,
        "tl_green_left": tl_green_left,
        "tl_red_left": tl_red_left,
        "center_obstacle_prox": center_prox,
        "left_obstacle_prox": left_prox,
        "right_obstacle_prox": right_prox,
        "pedestrian_danger": ped_danger,
        "vehicle_count_norm": vehicle_count_norm,
        "center_blocked": center_blocked,
        "left_clearance": left_clearance,
        "right_clearance": right_clearance,
        "lane_offset": lane_offset,
        "lane_curvature": lane_curvature,
        "edge_density_left": edge_left,
        "edge_density_center": edge_center,
        "edge_density_right": edge_right,
    }
    return context, action, steering, throttle, brake


def _process_split(
    split_dir: Path,
    split_name: str,
    class_names: List[str],
    processor: RoadImageProcessor,
    action_names: List[str],
    max_samples: int | None = None,
) -> pd.DataFrame:
    """Extract control targets & context features for all images in one YOLO split."""
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    image_paths = sorted(
        [
            p
            for p in img_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
    )
    if max_samples is not None and max_samples > 0:
        image_paths = image_paths[:max_samples]

    rows: List[Dict[str, Any]] = []
    for img_path in tqdm(image_paths, desc=f"Preparing {split_name}", ncols=90):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        detections = _parse_yolo_label_file(lbl_path, class_names)
        lane_metrics = processor.extract_lane_and_visual_metrics(bgr)
        ctx, action, steering, throttle, brake = extract_context_and_control_targets(
            detections, lane_metrics
        )

        stem_lower = img_path.stem.lower()
        if stem_lower.startswith("bdd100k_"):
            source_stream = "bdd100k"
        elif stem_lower.startswith("kitti_"):
            source_stream = "kitti"
        elif stem_lower.startswith("lisa_"):
            source_stream = "lisa"
        else:
            source_stream = "roboflow"

        row: Dict[str, Any] = {
            "image_path": str(img_path.resolve()),
            "label_path": str(lbl_path.resolve()) if lbl_path.exists() else "",
            "split": split_name,
            "source_stream": source_stream,
            "num_detections": len(detections),
            "action_id": int(action),
            "action_name": action_names[action],
            "steering": round(float(steering), 5),
            "throttle": round(float(throttle), 5),
            "brake": round(float(brake), 5),
        }
        for feat_name in CONTEXT_FEATURE_NAMES:
            row[feat_name] = round(float(ctx[feat_name]), 5)
        rows.append(row)

    return pd.DataFrame(rows)


def build_control_datasets(
    config: Dict[str, Any],
    raw_dir: Path,
    processed_dir: Path,
    max_samples_per_split: int | None = None,
    sample_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Convert raw Roboflow YOLO dataset into processed train/valid/test control CSVs."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    processor = RoadImageProcessor(config)
    fallback_classes = config["roboflow"]["classes"]
    class_names = load_class_names(raw_dir, fallback_classes)
    action_names = config["control"]["action_names"]
    seed = int(config.get("project", {}).get("seed", 42))

    # Resolve split directories (Roboflow uses train / valid / test, some exports use val)
    train_dir = raw_dir / "train"
    valid_dir = raw_dir / "valid" if (raw_dir / "valid").exists() else raw_dir / "val"
    test_dir = raw_dir / "test"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục train tại {raw_dir}. Hãy tải hoặc sinh dữ liệu trước."
        )

    train_df = _process_split(
        train_dir, "train", class_names, processor, action_names, max_samples_per_split
    )

    if valid_dir.exists() and (valid_dir / "images").exists():
        valid_df = _process_split(
            valid_dir, "valid", class_names, processor, action_names, max_samples_per_split
        )
    else:
        logger.warning("Không có thư mục valid riêng -> tách 15%% từ tập train.")
        train_df, valid_df = train_test_split(
            train_df, test_size=0.15, random_state=seed, stratify=train_df["action_id"]
        )
        valid_df = valid_df.copy()
        valid_df["split"] = "valid"

    if test_dir.exists() and (test_dir / "images").exists():
        test_df = _process_split(
            test_dir, "test", class_names, processor, action_names, max_samples_per_split
        )
    else:
        logger.warning("Không có thư mục test riêng -> tách 15%% từ tập train.")
        train_df, test_df = train_test_split(
            train_df, test_size=0.15, random_state=seed, stratify=train_df["action_id"]
        )
        test_df = test_df.copy()
        test_df["split"] = "test"

    out_paths = {
        "train": processed_dir / "train_control.csv",
        "valid": processed_dir / "valid_control.csv",
        "test": processed_dir / "test_control.csv",
    }
    train_df.to_csv(out_paths["train"], index=False, encoding="utf-8")
    valid_df.to_csv(out_paths["valid"], index=False, encoding="utf-8")
    test_df.to_csv(out_paths["test"], index=False, encoding="utf-8")

    # Refresh sample showcase folder with real representative test images per control action
    if sample_dir is not None and len(test_df) > 0:
        sample_dir.mkdir(parents=True, exist_ok=True)
        for old_img in sample_dir.glob("*.jpg"):
            old_img.unlink(missing_ok=True)
        for action_name in action_names:
            sub = test_df[test_df["action_name"] == action_name]
            if len(sub) > 0:
                chosen_row = sub.iloc[0]
                src_p = Path(str(chosen_row["image_path"]))
                stream_tag = str(chosen_row.get("source_stream", "real"))
                dst_p = sample_dir / f"sample_{stream_tag}_{action_name.lower()}.jpg"
                if src_p.exists():
                    shutil.copy2(src_p, dst_p)

    summary = {
        "raw_data_dir": str(raw_dir.resolve()),
        "roboflow_classes": class_names,
        "action_names": action_names,
        "context_features": CONTEXT_FEATURE_NAMES,
        "counts": {
            "train": int(len(train_df)),
            "valid": int(len(valid_df)),
            "test": int(len(test_df)),
        },
        "stream_distribution": {
            "train": train_df["source_stream"].value_counts().to_dict(),
            "valid": valid_df["source_stream"].value_counts().to_dict(),
            "test": test_df["source_stream"].value_counts().to_dict(),
        },
        "action_distribution": {
            "train": train_df["action_name"].value_counts().to_dict(),
            "valid": valid_df["action_name"].value_counts().to_dict(),
            "test": test_df["action_name"].value_counts().to_dict(),
        },
    }
    summary_path = processed_dir / "dataset_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(
        "Chuẩn bị dữ liệu hoàn tất: train=%d, valid=%d, test=%d (lưu tại %s)",
        len(train_df),
        len(valid_df),
        len(test_df),
        processed_dir,
    )
    return out_paths
