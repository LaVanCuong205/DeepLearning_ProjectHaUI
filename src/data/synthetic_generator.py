"""Synthetic Roboflow-Format (11-Class YOLO) Autonomous Driving Dataset Generator.

Sinh bộ dữ liệu ảnh camera hành trình ô tô + nhãn bounding box chuẩn 11 lớp
giống hệt cấu trúc của bộ dữ liệu Roboflow Universe:
    https://universe.roboflow.com/roboflow-gw7yv/self-driving-car

Mục đích:
- Cho phép chạy trọn vẹn quy trình huấn luyện, kiểm thử, đánh giá và demo ngay cả khi
  chưa có Roboflow API key.
- Khi thay bằng dữ liệu thật tải từ Roboflow Universe, toàn bộ pipeline từ `prepare`
  đến `train`, `evaluate`, `predict` và `demo` giữ nguyên 100% không cần sửa code.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml

logger = logging.getLogger("haui_autodrive")

ROBOFLOW_11_CLASSES = [
    "biker",
    "car",
    "pedestrian",
    "trafficLight",
    "trafficLight-Green",
    "trafficLight-GreenLeft",
    "trafficLight-Red",
    "trafficLight-RedLeft",
    "trafficLight-Yellow",
    "trafficLight-YellowLeft",
    "truck",
]

CLASS_TO_ID = {name: idx for idx, name in enumerate(ROBOFLOW_11_CLASSES)}


def _clip_box_to_yolo(
    x1: int, y1: int, x2: int, y2: int, w: int, h: int, cls_name: str
) -> Tuple[int, float, float, float, float]:
    x1 = max(0, min(w - 2, x1))
    y1 = max(0, min(h - 2, y1))
    x2 = max(x1 + 2, min(w - 1, x2))
    y2 = max(y1 + 2, min(h - 1, y2))
    xc = ((x1 + x2) / 2.0) / w
    yc = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / float(w)
    bh = (y2 - y1) / float(h)
    return CLASS_TO_ID[cls_name], xc, yc, bw, bh


def _draw_road_scene(
    w: int, h: int, road_curve: float, ego_offset: float, rng: random.Random
) -> np.ndarray:
    """Render a realistic perspective dashcam road background with sky, terrain, and lanes."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(h * rng.uniform(0.36, 0.42))

    # Sky gradient (daylight / overcast / dusk variation)
    sky_top = np.array(
        [rng.randint(175, 235), rng.randint(145, 200), rng.randint(105, 165)],
        dtype=np.float32,
    )
    sky_bot = np.array(
        [rng.randint(210, 248), rng.randint(200, 240), rng.randint(185, 225)],
        dtype=np.float32,
    )
    for y in range(horizon):
        t = y / max(1, horizon - 1)
        color = sky_top * (1 - t) + sky_bot * t
        img[y, :] = color.astype(np.uint8)

    # Roadside terrain (grass/sidewalk)
    grass_color = (rng.randint(45, 85), rng.randint(85, 130), rng.randint(45, 80))
    img[horizon:, :] = grass_color

    # Distant trees / buildings silhouette along horizon
    for _ in range(rng.randint(6, 12)):
        bx = rng.randint(0, w - 20)
        bw = rng.randint(14, 42)
        bh = rng.randint(12, 34)
        b_col = (rng.randint(55, 110), rng.randint(65, 115), rng.randint(55, 105))
        cv2.rectangle(img, (bx, max(0, horizon - bh)), (bx + bw, horizon), b_col, -1)

    # Perspective curved road polygon
    vanish_x = int(w * (0.5 + road_curve * 0.24))
    bottom_center = int(w * (0.5 - ego_offset * 0.16))
    road_half_bot = int(w * 0.48)
    road_half_top = int(w * 0.08)

    left_edge_pts = []
    right_edge_pts = []
    center_line_pts = []
    steps = 16
    for i in range(steps + 1):
        t = i / float(steps)  # 0 at bottom, 1 at horizon
        y = int(h - t * (h - horizon))
        # Quadratic curve shift
        cx = bottom_center * (1 - t) + vanish_x * t + (road_curve * w * 0.10) * (t * (1 - t) * 4)
        half_w = road_half_bot * (1 - t) + road_half_top * t
        left_edge_pts.append((int(cx - half_w), y))
        right_edge_pts.append((int(cx + half_w), y))
        center_line_pts.append((int(cx), y))

    road_poly = np.array(left_edge_pts + right_edge_pts[::-1], dtype=np.int32)
    asphalt = rng.randint(52, 82)
    cv2.fillPoly(img, [road_poly], (asphalt, asphalt, asphalt + 3))

    # Subtle asphalt grain texture
    noise = np.random.randint(-8, 9, size=(h - horizon, w, 3), dtype=np.int16)
    road_region = img[horizon:, :].astype(np.int16) + noise
    img[horizon:, :] = np.clip(road_region, 0, 255).astype(np.uint8)

    # Draw solid white outer lane boundaries
    for i in range(len(left_edge_pts) - 1):
        thickness = max(1, int(3 - 2 * (i / steps)))
        cv2.line(img, left_edge_pts[i], left_edge_pts[i + 1], (235, 235, 235), thickness, cv2.LINE_AA)
        cv2.line(img, right_edge_pts[i], right_edge_pts[i + 1], (235, 235, 235), thickness, cv2.LINE_AA)

    # Draw inner lane markings (dashed white/yellow)
    for i in range(0, len(center_line_pts) - 1, 2):
        thickness = max(1, int(2 - (i / steps)))
        # Center dashed yellow line
        cv2.line(
            img, center_line_pts[i], center_line_pts[i + 1], (40, 210, 240), thickness, cv2.LINE_AA
        )
        # Sub-lane dividers at 1/3 and 2/3
        lx1 = int(0.55 * left_edge_pts[i][0] + 0.45 * center_line_pts[i][0])
        lx2 = int(0.55 * left_edge_pts[i + 1][0] + 0.45 * center_line_pts[i + 1][0])
        rx1 = int(0.55 * right_edge_pts[i][0] + 0.45 * center_line_pts[i][0])
        rx2 = int(0.55 * right_edge_pts[i + 1][0] + 0.45 * center_line_pts[i + 1][0])
        cv2.line(
            img,
            (lx1, center_line_pts[i][1]),
            (lx2, center_line_pts[i + 1][1]),
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )
        cv2.line(
            img,
            (rx1, center_line_pts[i][1]),
            (rx2, center_line_pts[i + 1][1]),
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )

    return img


def _draw_vehicle(
    img: np.ndarray,
    xc: int,
    y_bot: int,
    scale: float,
    is_truck: bool,
    rng: random.Random,
) -> Tuple[int, int, int, int]:
    """Draw a stylized rear-view car or truck and return (x1, y1, x2, y2)."""
    bw = int((76 if is_truck else 62) * scale)
    bh = int((68 if is_truck else 44) * scale)
    bw = max(16, bw)
    bh = max(14, bh)
    x1 = xc - bw // 2
    x2 = xc + bw // 2
    y1 = y_bot - bh
    y2 = y_bot

    body_palette = [
        (45, 50, 185),
        (175, 65, 45),
        (210, 210, 215),
        (55, 60, 65),
        (45, 130, 185),
        (60, 140, 80),
    ]
    body_color = rng.choice(body_palette)
    # Shadow under vehicle
    cv2.rectangle(img, (x1 + 2, y2 - 4), (x2 - 2, min(img.shape[0] - 1, y2 + 3)), (28, 28, 28), -1)
    # Main body
    cv2.rectangle(img, (x1, y1 + int(bh * 0.28)), (x2, y2 - int(bh * 0.12)), body_color, -1)
    # Cabin / cargo box
    if is_truck:
        cv2.rectangle(img, (x1 + 2, y1), (x2 - 2, y1 + int(bh * 0.72)), (200, 205, 210), -1)
        cv2.rectangle(img, (x1 + 2, y1), (x2 - 2, y1 + int(bh * 0.72)), (90, 90, 95), 1)
    else:
        cabin_pad = max(3, bw // 6)
        cv2.rectangle(
            img, (x1 + cabin_pad, y1), (x2 - cabin_pad, y1 + int(bh * 0.42)), body_color, -1
        )
        # Rear windshield
        cv2.rectangle(
            img,
            (x1 + cabin_pad + 2, y1 + 3),
            (x2 - cabin_pad - 2, y1 + int(bh * 0.36)),
            (40, 48, 56),
            -1,
        )
    # Taillights
    tl_h = max(3, bh // 7)
    tl_w = max(4, bw // 6)
    cv2.rectangle(
        img,
        (x1 + 2, y1 + int(bh * 0.44)),
        (x1 + 2 + tl_w, y1 + int(bh * 0.44) + tl_h),
        (35, 35, 240),
        -1,
    )
    cv2.rectangle(
        img,
        (x2 - 2 - tl_w, y1 + int(bh * 0.44)),
        (x2 - 2, y1 + int(bh * 0.44) + tl_h),
        (35, 35, 240),
        -1,
    )
    # Tires
    tw = max(4, bw // 5)
    th = max(4, bh // 5)
    cv2.rectangle(img, (x1 + 2, y2 - th), (x1 + 2 + tw, y2), (22, 22, 22), -1)
    cv2.rectangle(img, (x2 - 2 - tw, y2 - th), (x2 - 2, y2), (22, 22, 22), -1)
    return x1, y1, x2, y2


def _draw_pedestrian_or_biker(
    img: np.ndarray, xc: int, y_bot: int, scale: float, is_biker: bool, rng: random.Random
) -> Tuple[int, int, int, int]:
    """Draw a stylized pedestrian or cyclist and return bounding box."""
    bh = max(18, int(52 * scale))
    bw = max(10, int((28 if is_biker else 18) * scale))
    x1, x2 = xc - bw // 2, xc + bw // 2
    y1, y2 = y_bot - bh, y_bot

    shirt_col = rng.choice([(40, 110, 220), (220, 180, 50), (60, 190, 120), (210, 80, 160)])
    head_r = max(3, bh // 9)
    # Head
    cv2.circle(img, (xc, y1 + head_r + 1), head_r, (165, 195, 225), -1)
    # Torso
    cv2.rectangle(
        img, (xc - bw // 3, y1 + 2 * head_r), (xc + bw // 3, y1 + int(bh * 0.62)), shirt_col, -1
    )
    # Legs
    cv2.line(img, (xc - 2, y1 + int(bh * 0.62)), (xc - bw // 4, y2), (45, 45, 60), 2)
    cv2.line(img, (xc + 2, y1 + int(bh * 0.62)), (xc + bw // 4, y2), (45, 45, 60), 2)
    if is_biker:
        wheel_r = max(4, bh // 6)
        cv2.circle(img, (xc - bw // 3, y2 - wheel_r), wheel_r, (30, 30, 30), 2)
        cv2.circle(img, (xc + bw // 3, y2 - wheel_r), wheel_r, (30, 30, 30), 2)
    return x1, y1, x2, y2


def _draw_traffic_light(
    img: np.ndarray, xc: int, y_top: int, state_cls: str
) -> Tuple[int, int, int, int]:
    """Draw an overhead/pole traffic light with glowing Red/Yellow/Green lamp."""
    bw, bh = 18, 44
    x1, x2 = xc - bw // 2, xc + bw // 2
    y1, y2 = y_top, y_top + bh
    # Support pole
    cv2.line(img, (xc, y2), (xc, min(img.shape[0] - 1, y2 + 45)), (85, 85, 85), 2)
    # Housing
    cv2.rectangle(img, (x1, y1), (x2, y2), (30, 32, 35), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (90, 90, 90), 1)

    r_pos = (xc, y1 + 9)
    y_pos = (xc, y1 + 22)
    g_pos = (xc, y1 + 35)
    # Dim inactive lamps
    cv2.circle(img, r_pos, 4, (25, 25, 55), -1)
    cv2.circle(img, y_pos, 4, (25, 50, 55), -1)
    cv2.circle(img, g_pos, 4, (25, 55, 25), -1)

    if "Red" in state_cls:
        cv2.circle(img, r_pos, 6, (25, 40, 255), -1)
        cv2.circle(img, r_pos, 4, (120, 140, 255), -1)
    elif "Yellow" in state_cls:
        cv2.circle(img, y_pos, 6, (20, 230, 255), -1)
        cv2.circle(img, y_pos, 4, (140, 250, 255), -1)
    elif "Green" in state_cls:
        cv2.circle(img, g_pos, 6, (40, 245, 55), -1)
        cv2.circle(img, g_pos, 4, (150, 255, 160), -1)

    # Small left-arrow indicator when *Left class
    if "Left" in state_cls:
        cv2.arrowedLine(img, (x1 + 3, y2 - 5), (x1 - 7, y2 - 5), (240, 240, 240), 1, tipLength=0.45)

    return x1, y1, x2, y2


def _generate_single_sample(
    w: int, h: int, scenario: str, rng: random.Random
) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]]]:
    """Generate one synthetic dashcam image and its Roboflow 11-class YOLO annotations."""
    if scenario == "steer_left":
        road_curve = rng.uniform(-0.78, -0.22)
        ego_offset = rng.uniform(0.05, 0.30)
    elif scenario == "steer_right":
        road_curve = rng.uniform(0.22, 0.78)
        ego_offset = rng.uniform(-0.30, -0.05)
    else:
        road_curve = rng.uniform(-0.18, 0.18)
        ego_offset = rng.uniform(-0.12, 0.12)

    img = _draw_road_scene(w, h, road_curve, ego_offset, rng)
    boxes: List[Tuple[int, float, float, float, float]] = []

    if scenario == "stop":
        mode = rng.choice(["red_light", "pedestrian_close", "center_blocked"])
        if mode == "red_light":
            tl_cls = rng.choice(["trafficLight-Red", "trafficLight-RedLeft"])
            bx = _draw_traffic_light(img, rng.randint(int(w * 0.25), int(w * 0.75)), rng.randint(14, 34), tl_cls)
            boxes.append(_clip_box_to_yolo(*bx, w, h, tl_cls))
            if rng.random() < 0.65:
                v_cls = rng.choice(["car", "truck"])
                vbx = _draw_vehicle(
                    img, int(w * rng.uniform(0.42, 0.58)), int(h * rng.uniform(0.68, 0.84)),
                    rng.uniform(0.75, 1.15), v_cls == "truck", rng
                )
                boxes.append(_clip_box_to_yolo(*vbx, w, h, v_cls))
        elif mode == "pedestrian_close":
            p_cls = rng.choice(["pedestrian", "biker"])
            pbx = _draw_pedestrian_or_biker(
                img, int(w * rng.uniform(0.36, 0.64)), int(h * rng.uniform(0.74, 0.90)),
                rng.uniform(0.95, 1.35), p_cls == "biker", rng
            )
            boxes.append(_clip_box_to_yolo(*pbx, w, h, p_cls))
        else:
            v_cls = rng.choice(["car", "truck"])
            vbx = _draw_vehicle(
                img, int(w * rng.uniform(0.43, 0.57)), int(h * rng.uniform(0.82, 0.94)),
                rng.uniform(1.25, 1.55), v_cls == "truck", rng
            )
            boxes.append(_clip_box_to_yolo(*vbx, w, h, v_cls))

    elif scenario == "slow_down":
        mode = rng.choice(["yellow_light", "mid_vehicle"])
        if mode == "yellow_light":
            tl_cls = rng.choice(["trafficLight-Yellow", "trafficLight-YellowLeft"])
            bx = _draw_traffic_light(img, rng.randint(int(w * 0.25), int(w * 0.75)), rng.randint(16, 36), tl_cls)
            boxes.append(_clip_box_to_yolo(*bx, w, h, tl_cls))
        else:
            v_cls = rng.choice(["car", "truck"])
            vbx = _draw_vehicle(
                img, int(w * rng.uniform(0.42, 0.58)), int(h * rng.uniform(0.66, 0.77)),
                rng.uniform(0.78, 1.02), v_cls == "truck", rng
            )
            boxes.append(_clip_box_to_yolo(*vbx, w, h, v_cls))
            # Also block sides slightly so slowing down is preferred over lane change
            if rng.random() < 0.7:
                side_x = int(w * rng.uniform(0.18, 0.28))
                sbx = _draw_vehicle(img, side_x, int(h * rng.uniform(0.70, 0.84)), rng.uniform(0.7, 0.95), False, rng)
                boxes.append(_clip_box_to_yolo(*sbx, w, h, "car"))
                side_x2 = int(w * rng.uniform(0.72, 0.82))
                sbx2 = _draw_vehicle(img, side_x2, int(h * rng.uniform(0.70, 0.84)), rng.uniform(0.7, 0.95), False, rng)
                boxes.append(_clip_box_to_yolo(*sbx2, w, h, "car"))

    elif scenario == "go_straight":
        if rng.random() < 0.55:
            bx = _draw_traffic_light(
                img, rng.randint(int(w * 0.25), int(w * 0.75)), rng.randint(14, 34), "trafficLight-Green"
            )
            boxes.append(_clip_box_to_yolo(*bx, w, h, "trafficLight-Green"))
        # Optional distant car
        if rng.random() < 0.45:
            vbx = _draw_vehicle(
                img, int(w * rng.uniform(0.44, 0.56)), int(h * rng.uniform(0.51, 0.59)),
                rng.uniform(0.32, 0.48), False, rng
            )
            boxes.append(_clip_box_to_yolo(*vbx, w, h, "car"))

    elif scenario == "steer_left":
        if rng.random() < 0.38:
            bx = _draw_traffic_light(
                img, rng.randint(int(w * 0.22), int(w * 0.55)), rng.randint(14, 32), "trafficLight-GreenLeft"
            )
            boxes.append(_clip_box_to_yolo(*bx, w, h, "trafficLight-GreenLeft"))
        # Obstacle on right/center-right pushing ego car to steer left
        v_cls = rng.choice(["car", "truck"])
        vbx = _draw_vehicle(
            img, int(w * rng.uniform(0.60, 0.80)), int(h * rng.uniform(0.70, 0.86)),
            rng.uniform(0.80, 1.15), v_cls == "truck", rng
        )
        boxes.append(_clip_box_to_yolo(*vbx, w, h, v_cls))

    elif scenario == "steer_right":
        # Obstacle on left/center-left pushing ego car to steer right
        v_cls = rng.choice(["car", "truck"])
        vbx = _draw_vehicle(
            img, int(w * rng.uniform(0.20, 0.40)), int(h * rng.uniform(0.70, 0.86)),
            rng.uniform(0.80, 1.15), v_cls == "truck", rng
        )
        boxes.append(_clip_box_to_yolo(*vbx, w, h, v_cls))
        if rng.random() < 0.35:
            bx = _draw_traffic_light(
                img, rng.randint(int(w * 0.50), int(w * 0.78)), rng.randint(14, 32), "trafficLight-Green"
            )
            boxes.append(_clip_box_to_yolo(*bx, w, h, "trafficLight-Green"))

    # Add slight lighting/shadow realism
    alpha = rng.uniform(0.88, 1.12)
    beta = rng.uniform(-12, 12)
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return img, boxes


def generate_synthetic_roboflow_dataset(
    config: Dict[str, Any], target_dir: Path, sample_dir: Path | None = None
) -> Path:
    """Generate train/valid/test splits in exact Roboflow YOLOv8 format."""
    syn_cfg = config.get("synthetic_data", {})
    w = int(syn_cfg.get("image_width", 320))
    h = int(syn_cfg.get("image_height", 240))
    splits = {
        "train": int(syn_cfg.get("num_train", 900)),
        "valid": int(syn_cfg.get("num_valid", 180)),
        "test": int(syn_cfg.get("num_test", 180)),
    }
    scenarios = ["stop", "slow_down", "go_straight", "steer_left", "steer_right"]
    rng = random.Random(int(config.get("project", {}).get("seed", 42)))

    target_dir.mkdir(parents=True, exist_ok=True)
    if sample_dir is not None:
        sample_dir.mkdir(parents=True, exist_ok=True)

    saved_samples: set[str] = set()

    for split_name, count in splits.items():
        img_dir = target_dir / split_name / "images"
        lbl_dir = target_dir / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Đang sinh %d ảnh chuẩn Roboflow 11 lớp cho tập `%s`...", count, split_name)
        for idx in range(count):
            scenario = scenarios[idx % len(scenarios)]
            img, boxes = _generate_single_sample(w, h, scenario, rng)
            stem = f"{split_name}_{idx:05d}_{scenario}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            with (lbl_dir / f"{stem}.txt").open("w", encoding="utf-8") as f:
                for cls_id, xc, yc, bw, bh in boxes:
                    f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

            if sample_dir is not None and split_name == "test" and scenario not in saved_samples:
                cv2.imwrite(str(sample_dir / f"sample_{scenario}.jpg"), img)
                saved_samples.add(scenario)

    data_yaml = {
        "path": str(target_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(ROBOFLOW_11_CLASSES),
        "names": ROBOFLOW_11_CLASSES,
        "source": "Synthetic Roboflow-compatible generator (schema: roboflow-gw7yv/self-driving-car)",
    }
    with (target_dir / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)

    logger.info("Đã tạo xong bộ dữ liệu chuẩn Roboflow tại: %s", target_dir)
    return target_dir
