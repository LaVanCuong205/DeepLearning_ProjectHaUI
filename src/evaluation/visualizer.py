"""Publication-Quality Visualization Generators (300 DPI) for Academic Reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)


def plot_training_curves(history_csv: Path, output_path: Path) -> Path:
    """Plot 2x2 training & validation curves (Loss, Accuracy, Macro-F1, Steering MAE)."""
    df = pd.read_csv(history_csv)
    epochs = df["epoch"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "Quá trình huấn luyện mạng lai CNN + DNN điều khiển ô tô tự hành",
        fontsize=14,
        fontweight="bold",
    )

    # 1. Total Loss
    axes[0, 0].plot(epochs, df["train_loss_total"], label="Train Loss", marker="o", lw=2)
    axes[0, 0].plot(epochs, df["val_loss_total"], label="Validation Loss", marker="s", lw=2)
    axes[0, 0].set_title("Tổng hàm mất mát đa nhiệm (Multi-Task Loss)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()

    # 2. Classification Accuracy
    axes[0, 1].plot(epochs, df["train_accuracy"] * 100, label="Train Acc (%)", marker="o", lw=2)
    axes[0, 1].plot(epochs, df["val_accuracy"] * 100, label="Val Acc (%)", marker="s", lw=2)
    axes[0, 1].set_title("Độ chính xác phân loại lệnh điều khiển")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy (%)")
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].legend()

    # 3. Macro F1-Score
    axes[1, 0].plot(epochs, df["train_macro_f1"], label="Train Macro-F1", marker="o", lw=2)
    axes[1, 0].plot(epochs, df["val_macro_f1"], label="Val Macro-F1", marker="s", lw=2)
    axes[1, 0].set_title("Chỉ số Macro F1-Score (5 hành động)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Macro F1")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].legend()

    # 4. Steering MAE
    axes[1, 1].plot(epochs, df["train_steering_mae"], label="Train Steering MAE", marker="o", lw=2)
    axes[1, 1].plot(epochs, df["val_steering_mae"], label="Val Steering MAE", marker="s", lw=2)
    axes[1, 1].set_title("Sai số tuyệt đối trung bình góc lái (Steering MAE)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("MAE (normalized [-1, 1])")
    axes[1, 1].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm: np.ndarray, action_names: List[str], output_path: Path
) -> Path:
    """Plot annotated confusion matrix with counts and row-normalized percentages."""
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=action_names,
        yticklabels=action_names,
        vmin=0.0,
        vmax=1.0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Ma trận nhầm lẫn (Confusion Matrix) - Dự đoán lệnh điều khiển")
    ax.set_xlabel("Nhãn dự đoán (Predicted Action)")
    ax.set_ylabel("Nhãn thực tế (Ground Truth Action)")
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_continuous_control_evaluation(
    y_true_ctrl: np.ndarray, y_pred_ctrl: np.ndarray, output_path: Path
) -> Path:
    """Plot steering ground-truth vs prediction, error distribution, and throttle/brake MAE."""
    steer_true, steer_pred = y_true_ctrl[:, 0], y_pred_ctrl[:, 0]
    errors = steer_pred - steer_true
    maes = [
        float(np.mean(np.abs(y_pred_ctrl[:, 0] - y_true_ctrl[:, 0]))),
        float(np.mean(np.abs(y_pred_ctrl[:, 1] - y_true_ctrl[:, 1]))),
        float(np.mean(np.abs(y_pred_ctrl[:, 2] - y_true_ctrl[:, 2]))),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle(
        "Đánh giá hồi quy tín hiệu điều khiển liên tục (Steering, Throttle, Brake)",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Steering scatter
    axes[0].scatter(steer_true, steer_pred, alpha=0.65, edgecolors="k", linewidths=0.3, s=28)
    axes[0].plot([-1, 1], [-1, 1], "r--", lw=1.8, label="Ideal (y = x)")
    axes[0].set_title("Góc lái thực tế vs Dự đoán")
    axes[0].set_xlabel("Ground Truth Steering")
    axes[0].set_ylabel("Predicted Steering")
    axes[0].set_xlim(-1.05, 1.05)
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].legend()

    # 2. Steering residual histogram
    axes[1].hist(errors, bins=25, color="#2b8cbe", edgecolor="black", alpha=0.8)
    axes[1].axvline(0.0, color="red", linestyle="--", lw=1.5)
    axes[1].set_title(f"Phân phối sai số góc lái (MAE = {maes[0]:.4f})")
    axes[1].set_xlabel("Prediction Error (Pred - True)")
    axes[1].set_ylabel("Số lượng mẫu")

    # 3. MAE bar chart for 3 continuous channels
    bars = axes[2].bar(
        ["Steering\n[-1, 1]", "Throttle\n[0, 1]", "Brake\n[0, 1]"],
        maes,
        color=["#1f77b4", "#2ca02c", "#d62728"],
        width=0.55,
    )
    axes[2].set_title("So sánh MAE 3 kênh điều khiển")
    axes[2].set_ylabel("Mean Absolute Error (MAE)")
    axes[2].set_ylim(0, max(maes) * 1.35 + 0.02)
    for bar, val in zip(bars, maes):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.004,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_image_processing_stages(
    stages: Dict[str, np.ndarray], output_path: Path
) -> Path:
    """Visualize the 6 OpenCV image processing steps feeding the CNN+DNN model."""
    panels = [
        ("1. Ảnh gốc camera hành trình", stages["original_rgb"], None),
        ("2. Cân bằng sáng CLAHE (LAB)", stages["clahe_rgb"], None),
        ("3. Cắt vùng quan tâm (ROI)", stages["roi_rgb"], None),
        ("4. Phát hiện biên Canny", stages["canny_edges"], "gray"),
        ("5. Nhận diện làn đường (Hough)", stages["lane_overlay_rgb"], None),
        ("6. Đầu vào mạng CNN (128x128 YUV)", stages["yuv_cnn_input"], None),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle(
        "Pipeline xử lý hình ảnh OpenCV trước khi đưa vào mạng CNN kết hợp DNN",
        fontsize=14,
        fontweight="bold",
    )
    for ax, (title, img, cmap) in zip(axes.flat, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path
