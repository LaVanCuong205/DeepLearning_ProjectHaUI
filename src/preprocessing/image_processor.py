"""OpenCV Image Processing Pipeline for Autonomous Car Control.

Thực hiện các bước xử lý ảnh kinh điển kết hợp học sâu:
1. Chuẩn hóa ánh sáng thích nghi bằng CLAHE (không gian LAB).
2. Tách vùng quan tâm ROI (Region of Interest) tập trung vào mặt đường và giao thông.
3. Phát hiện biên Canny + Biến đổi Hough xác suất để ước lượng làn đường, độ lệch tâm
   và độ cong mặt đường.
4. Phân tích mật độ vật cản 3 vùng (trái / giữa / phải) và tín hiệu màu đèn giao thông HSV.
5. Chuyển đổi không gian màu YUV (theo chuẩn NVIDIA PilotNet) và chuẩn hóa tensor đầu vào CNN.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

CONTEXT_FEATURE_NAMES: List[str] = [
    "tl_red",
    "tl_yellow",
    "tl_green",
    "tl_green_left",
    "tl_red_left",
    "center_obstacle_prox",
    "left_obstacle_prox",
    "right_obstacle_prox",
    "pedestrian_danger",
    "vehicle_count_norm",
    "center_blocked",
    "left_clearance",
    "right_clearance",
    "lane_offset",
    "lane_curvature",
    "edge_density_left",
    "edge_density_center",
    "edge_density_right",
]


class RoadImageProcessor:
    """Preprocessor converting raw road BGR images into CNN tensors and visual features."""

    def __init__(self, config: Dict[str, Any]) -> None:
        prep_cfg = config.get("preprocessing", {})
        img_size = prep_cfg.get("image_size", [128, 128])
        self.target_h = int(img_size[0])
        self.target_w = int(img_size[1])
        self.roi_top_ratio = float(prep_cfg.get("roi_top_ratio", 0.28))
        self.roi_bottom_ratio = float(prep_cfg.get("roi_bottom_ratio", 0.96))
        self.use_clahe = bool(prep_cfg.get("use_clahe", True))
        self.color_space = str(prep_cfg.get("color_space", "RGB")).upper()
        self.normalize_mode = str(prep_cfg.get("normalize_mode", "imagenet")).lower()
        self.canny_low = int(prep_cfg.get("canny_low", 50))
        self.canny_high = int(prep_cfg.get("canny_high", 150))
        self.hough_rho = int(prep_cfg.get("hough_rho", 2))
        self.hough_theta = np.deg2rad(float(prep_cfg.get("hough_theta_deg", 1.0)))
        self.hough_threshold = int(prep_cfg.get("hough_threshold", 25))
        self.hough_min_line_len = int(prep_cfg.get("hough_min_line_len", 20))
        self.hough_max_line_gap = int(prep_cfg.get("hough_max_line_gap", 15))

    def apply_clahe(self, bgr_image: np.ndarray) -> np.ndarray:
        """Apply adaptive histogram equalization on L-channel in LAB color space."""
        if not self.use_clahe:
            return bgr_image.copy()
        lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def crop_roi(self, bgr_image: np.ndarray) -> np.ndarray:
        """Crop the driving Region of Interest (keeps traffic lights + road surface)."""
        h, _ = bgr_image.shape[:2]
        y1 = max(0, int(h * 0.08))
        y2 = min(h, int(h * self.roi_bottom_ratio))
        return bgr_image[y1:y2, :]

    def preprocess_for_cnn(self, bgr_image: np.ndarray) -> np.ndarray:
        """Convert BGR road frame to normalized float32 CHW array for CNN backbone."""
        roi = self.crop_roi(bgr_image)
        resized = cv2.resize(
            roi, (self.target_w, self.target_h), interpolation=cv2.INTER_AREA
        )
        enhanced = self.apply_clahe(resized)
        if self.color_space == "YUV":
            converted = cv2.cvtColor(enhanced, cv2.COLOR_BGR2YUV)
        else:
            converted = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)

        if self.normalize_mode == "imagenet" and self.color_space == "RGB":
            arr = converted.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr = (arr - mean) / std
        else:
            arr = converted.astype(np.float32) / 127.5 - 1.0  # [-1, 1]
        return np.transpose(arr, (2, 0, 1))  # CHW

    def extract_lane_and_visual_metrics(
        self, bgr_image: np.ndarray
    ) -> Dict[str, Any]:
        """Run Canny + Hough lane detection and compute geometric & edge metrics."""
        h, w = bgr_image.shape[:2]
        enhanced = self.apply_clahe(bgr_image)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, self.canny_low, self.canny_high)

        # Mask road trapezoid (lower road region)
        road_y_top = int(h * max(self.roi_top_ratio, 0.45))
        road_y_bot = int(h * self.roi_bottom_ratio)
        polygon = np.array(
            [
                [
                    (int(w * 0.02), road_y_bot),
                    (int(w * 0.28), road_y_top),
                    (int(w * 0.72), road_y_top),
                    (int(w * 0.98), road_y_bot),
                ]
            ],
            dtype=np.int32,
        )
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, polygon, 255)
        masked_edges = cv2.bitwise_and(edges, mask)

        lines = cv2.HoughLinesP(
            masked_edges,
            rho=self.hough_rho,
            theta=self.hough_theta,
            threshold=self.hough_threshold,
            minLineLength=self.hough_min_line_len,
            maxLineGap=self.hough_max_line_gap,
        )

        left_lines: List[Tuple[float, float]] = []
        right_lines: List[Tuple[float, float]] = []
        raw_segments: List[Tuple[int, int, int, int]] = []

        if lines is not None and len(lines) > 0:
            for line in np.reshape(lines, (-1, 4)):
                x1, y1, x2, y2 = [int(v) for v in line]
                if x2 == x1:
                    continue
                slope = (y2 - y1) / float(x2 - x1)
                if abs(slope) < 0.28 or abs(slope) > 4.0:
                    continue
                intercept = y1 - slope * x1
                raw_segments.append((x1, y1, x2, y2))
                if slope < 0 and max(x1, x2) < w * 0.62:
                    left_lines.append((slope, intercept))
                elif slope > 0 and min(x1, x2) > w * 0.38:
                    right_lines.append((slope, intercept))

        # Estimate bottom lane intersections to compute lane offset & curvature
        y_eval_bot = float(road_y_bot)
        y_eval_top = float(road_y_top)
        left_x_bot: Optional[float] = None
        right_x_bot: Optional[float] = None
        left_x_top: Optional[float] = None
        right_x_top: Optional[float] = None

        if left_lines:
            l_slope = float(np.median([s for s, _ in left_lines]))
            l_inter = float(np.median([b for _, b in left_lines]))
            left_x_bot = (y_eval_bot - l_inter) / l_slope
            left_x_top = (y_eval_top - l_inter) / l_slope

        if right_lines:
            r_slope = float(np.median([s for s, _ in right_lines]))
            r_inter = float(np.median([b for _, b in right_lines]))
            right_x_bot = (y_eval_bot - r_inter) / r_slope
            right_x_top = (y_eval_top - r_inter) / r_slope

        img_center = w * 0.5
        if left_x_bot is not None and right_x_bot is not None:
            lane_center_bot = 0.5 * (left_x_bot + right_x_bot)
            lane_center_top = 0.5 * (left_x_top + right_x_top)
            lane_offset = np.clip((lane_center_bot - img_center) / (w * 0.35), -1.0, 1.0)
            lane_curvature = np.clip(
                (lane_center_top - lane_center_bot) / (w * 0.30), -1.0, 1.0
            )
        elif left_x_bot is not None and left_x_top is not None:
            lane_offset = np.clip((left_x_bot + w * 0.32 - img_center) / (w * 0.35), -1.0, 1.0)
            lane_curvature = np.clip((left_x_top - left_x_bot - w * 0.18) / (w * 0.35), -1.0, 1.0)
        elif right_x_bot is not None and right_x_top is not None:
            lane_offset = np.clip((right_x_bot - w * 0.32 - img_center) / (w * 0.35), -1.0, 1.0)
            lane_curvature = np.clip((right_x_top - right_x_bot + w * 0.18) / (w * 0.35), -1.0, 1.0)
        else:
            lane_offset = 0.0
            lane_curvature = 0.0

        # Edge densities across Left / Center / Right road sectors
        road_band = edges[road_y_top:road_y_bot, :]
        bw = road_band.shape[1]
        third = max(1, bw // 3)
        edge_left = float(np.mean(road_band[:, :third] > 0))
        edge_center = float(np.mean(road_band[:, third : 2 * third] > 0))
        edge_right = float(np.mean(road_band[:, 2 * third :] > 0))

        # Normalize densities smoothly into [0, 1]
        edge_density_left = float(np.clip(edge_left * 4.0, 0.0, 1.0))
        edge_density_center = float(np.clip(edge_center * 4.0, 0.0, 1.0))
        edge_density_right = float(np.clip(edge_right * 4.0, 0.0, 1.0))

        return {
            "lane_offset": float(lane_offset),
            "lane_curvature": float(lane_curvature),
            "edge_density_left": edge_density_left,
            "edge_density_center": edge_density_center,
            "edge_density_right": edge_density_right,
            "edges": edges,
            "masked_edges": masked_edges,
            "raw_segments": raw_segments,
            "left_lane_pts": (
                (int(np.clip(left_x_bot, 0, w - 1)), int(y_eval_bot)),
                (int(np.clip(left_x_top, 0, w - 1)), int(y_eval_top)),
            )
            if left_x_bot is not None and left_x_top is not None
            else None,
            "right_lane_pts": (
                (int(np.clip(right_x_bot, 0, w - 1)), int(y_eval_bot)),
                (int(np.clip(right_x_top, 0, w - 1)), int(y_eval_top)),
            )
            if right_x_bot is not None and right_x_top is not None
            else None,
        }

    def estimate_context_from_image_only(self, bgr_image: np.ndarray) -> np.ndarray:
        """Estimate the 18-dim DNN context vector purely via OpenCV when YOLO labels are absent.

        Used during live inference on arbitrary unseen road images.
        """
        h, w = bgr_image.shape[:2]
        lane_info = self.extract_lane_and_visual_metrics(bgr_image)

        # 1. Traffic light HSV saliency in upper 42% of frame
        upper = bgr_image[: int(h * 0.45), :]
        hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)

        red_mask1 = cv2.inRange(hsv, np.array([0, 130, 140]), np.array([10, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([165, 130, 140]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        yellow_mask = cv2.inRange(hsv, np.array([18, 130, 150]), np.array([36, 255, 255]))
        green_mask = cv2.inRange(hsv, np.array([42, 110, 130]), np.array([92, 255, 255]))

        upper_area = float(max(1, upper.shape[0] * upper.shape[1]))
        red_ratio = float(np.sum(red_mask > 0)) / upper_area
        yellow_ratio = float(np.sum(yellow_mask > 0)) / upper_area
        green_ratio = float(np.sum(green_mask > 0)) / upper_area

        # Threshold tuned for signal lamps (bright compact color blobs)
        tl_red = 1.0 if red_ratio > 0.0012 and red_ratio >= max(yellow_ratio, green_ratio) else 0.0
        tl_yellow = (
            1.0
            if yellow_ratio > 0.0012 and yellow_ratio > red_ratio and yellow_ratio >= green_ratio
            else 0.0
        )
        tl_green = (
            1.0
            if green_ratio > 0.0012 and green_ratio > max(red_ratio, yellow_ratio)
            else 0.0
        )

        # 2. Road zone obstacle proximity proxy from mid-lower vertical gradients & color contrast
        road_mid = bgr_image[int(h * 0.48) : int(h * 0.88), :]
        gray_mid = cv2.cvtColor(road_mid, cv2.COLOR_BGR2GRAY)
        sobel_x = np.abs(cv2.Sobel(gray_mid, cv2.CV_32F, 1, 0, ksize=3))
        sobel_y = np.abs(cv2.Sobel(gray_mid, cv2.CV_32F, 0, 1, ksize=3))
        grad_mag = np.hypot(sobel_x, sobel_y)

        mw = grad_mag.shape[1]
        z1, z2 = mw // 3, (2 * mw) // 3
        left_prox = float(np.clip(np.mean(grad_mag[:, :z1]) / 95.0, 0.0, 1.0))
        center_prox = float(np.clip(np.mean(grad_mag[:, z1:z2]) / 95.0, 0.0, 1.0))
        right_prox = float(np.clip(np.mean(grad_mag[:, z2:]) / 95.0, 0.0, 1.0))

        center_blocked = 1.0 if center_prox > 0.58 else 0.0
        ped_danger = float(np.clip((center_prox - 0.55) * 1.8, 0.0, 1.0))
        veh_count_norm = float(np.clip((left_prox + center_prox + right_prox) / 2.2, 0.0, 1.0))

        features = np.array(
            [
                tl_red,
                tl_yellow,
                tl_green,
                0.0,  # tl_green_left
                0.0,  # tl_red_left
                center_prox,
                left_prox,
                right_prox,
                ped_danger,
                veh_count_norm,
                center_blocked,
                float(np.clip(1.0 - left_prox, 0.0, 1.0)),
                float(np.clip(1.0 - right_prox, 0.0, 1.0)),
                lane_info["lane_offset"],
                lane_info["lane_curvature"],
                lane_info["edge_density_left"],
                lane_info["edge_density_center"],
                lane_info["edge_density_right"],
            ],
            dtype=np.float32,
        )
        return features

    def render_lane_overlay(self, bgr_image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Draw detected lane lines and driving corridor onto a copy of the BGR frame."""
        overlay = bgr_image.copy()
        info = self.extract_lane_and_visual_metrics(bgr_image)

        for x1, y1, x2, y2 in info["raw_segments"]:
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 220, 255), 1, cv2.LINE_AA)

        left_pts = info["left_lane_pts"]
        right_pts = info["right_lane_pts"]
        if left_pts is not None:
            cv2.line(overlay, left_pts[0], left_pts[1], (0, 255, 100), 3, cv2.LINE_AA)
        if right_pts is not None:
            cv2.line(overlay, right_pts[0], right_pts[1], (0, 255, 100), 3, cv2.LINE_AA)

        if left_pts is not None and right_pts is not None:
            poly = np.array(
                [left_pts[0], left_pts[1], right_pts[1], right_pts[0]], dtype=np.int32
            )
            corridor = overlay.copy()
            cv2.fillPoly(corridor, [poly], (40, 200, 80))
            overlay = cv2.addWeighted(overlay, 0.78, corridor, 0.22, 0)

        return overlay, info

    def get_debug_stages(self, bgr_image: np.ndarray) -> Dict[str, np.ndarray]:
        """Return RGB images for each OpenCV preprocessing stage (for UI & report)."""
        enhanced = self.apply_clahe(bgr_image)
        roi = self.crop_roi(enhanced)
        lane_overlay, info = self.render_lane_overlay(bgr_image)
        cnn_resized = cv2.resize(roi, (self.target_w, self.target_h))
        yuv_vis = cv2.cvtColor(cnn_resized, cv2.COLOR_BGR2YUV)

        return {
            "original_rgb": cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB),
            "clahe_rgb": cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB),
            "roi_rgb": cv2.cvtColor(roi, cv2.COLOR_BGR2RGB),
            "canny_edges": info["edges"],
            "masked_edges": info["masked_edges"],
            "lane_overlay_rgb": cv2.cvtColor(lane_overlay, cv2.COLOR_BGR2RGB),
            "yuv_cnn_input": yuv_vis,
        }
