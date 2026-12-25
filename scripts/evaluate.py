"""Standalone evaluation & academic figure generation script."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import AutonomousDrivingDataset, create_dataloaders
from src.evaluation.metrics import evaluate_model
from src.evaluation.visualizer import (
    plot_confusion_matrix,
    plot_continuous_control_evaluation,
    plot_image_processing_stages,
    plot_training_curves,
)
from src.inference.controller import AutonomousCarController
from src.models.hybrid_cnn_dnn import HybridCNNDNNController
from src.preprocessing.image_processor import RoadImageProcessor
from src.training.trainer import select_device
from src.utils import load_config, resolve_path, setup_logger


def _generate_sample_hud_grid(
    controller: AutonomousCarController,
    test_ds: AutonomousDrivingDataset,
    output_path: Path,
) -> Path:
    """Create a 5-panel visual showcase (one per control class) with HUD & Grad-CAM."""
    action_names = controller.action_names
    selected_indices = []
    for action_id in range(len(action_names)):
        matches = [i for i, a in enumerate(test_ds.action_ids) if int(a) == action_id]
        if matches:
            selected_indices.append(matches[0])

    n = len(selected_indices)
    if n == 0:
        return output_path

    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.0))
    if n == 1:
        axes = [axes]
    fig.suptitle(
        "Minh họa dự đoán điều khiển HUD + Grad-CAM trên tập kiểm thử (Test Set)",
        fontsize=13,
        fontweight="bold",
    )

    for ax, idx in zip(axes, selected_indices):
        img_path = test_ds.image_paths[idx]
        bgr = cv2.imread(img_path)
        ctx = test_ds.context_matrix[idx]
        gt_action = action_names[int(test_ds.action_ids[idx])]
        gt_steer = float(test_ds.controls[idx, 0])

        pred = controller.predict_frame(bgr, context_vector=ctx, compute_gradcam=True)
        hud_bgr = controller.render_hud(bgr, pred, blend_gradcam=True)
        hud_rgb = cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB)

        ax.imshow(hud_rgb)
        ax.set_title(
            f"GT: {gt_action} ({gt_steer:+.2f})\nPred: {pred['action_name']} ({pred['steering']:+.2f})",
            fontsize=9.5,
        )
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đánh giá mô hình CNN + DNN trên tập test và xuất biểu đồ khoa học."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    logger = setup_logger()
    config = load_config(args.config)

    processed_dir = resolve_path(config["paths"]["processed_data_dir"])
    checkpoint_dir = resolve_path(config["paths"]["checkpoint_dir"])
    figure_dir = resolve_path(config["paths"]["figure_dir"])
    log_dir = resolve_path(config["paths"]["log_dir"])

    ckpt_path = Path(args.checkpoint) if args.checkpoint else checkpoint_dir / "best_model.pt"
    device = select_device(config.get("project", {}).get("device", "auto"))

    _, _, test_loader, _ = create_dataloaders(config, processed_dir)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    eval_cfg = dict(ckpt["config"])
    eval_cfg["model"] = dict(ckpt["config"]["model"])
    eval_cfg["model"]["cnn_pretrained"] = False
    model = HybridCNNDNNController(eval_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    action_names = ckpt["config"]["control"]["action_names"]
    report, arrays = evaluate_model(
        model,
        test_loader,
        device,
        action_names,
        output_json_path=log_dir / "evaluation_report.json",
    )

    # Generate all scientific figures
    history_csv = log_dir / "training_history.csv"
    if history_csv.exists():
        plot_training_curves(history_csv, figure_dir / "training_curves.png")

    plot_confusion_matrix(
        arrays["confusion_matrix"], action_names, figure_dir / "confusion_matrix.png"
    )
    plot_continuous_control_evaluation(
        arrays["y_true_ctrl"],
        arrays["y_pred_ctrl"],
        figure_dir / "continuous_control_eval.png",
    )

    # Image processing stages showcase on first test frame
    test_ds: AutonomousDrivingDataset = test_loader.dataset  # type: ignore[assignment]
    if len(test_ds) > 0:
        sample_bgr = cv2.imread(test_ds.image_paths[0])
        if sample_bgr is not None:
            processor = RoadImageProcessor(ckpt["config"])
            stages = processor.get_debug_stages(sample_bgr)
            plot_image_processing_stages(stages, figure_dir / "image_processing_pipeline.png")

        controller = AutonomousCarController(ckpt_path, device_pref=config["project"]["device"])
        _generate_sample_hud_grid(controller, test_ds, figure_dir / "sample_hud_predictions.png")

    cls = report["classification"]
    reg = report["regression"]
    gate = report["modality_fusion"]
    logger.info("=== KẾT QUẢ ĐÁNH GIÁ TẬP TEST (%d mẫu) ===", report["num_samples"])
    logger.info(
        "Phân loại lệnh: Accuracy = %.2f%% | Macro-F1 = %.4f | Precision = %.4f | Recall = %.4f",
        cls["accuracy"] * 100,
        cls["macro_f1"],
        cls["macro_precision"],
        cls["macro_recall"],
    )
    logger.info(
        "Hồi quy điều khiển: Steering MAE = %.4f (RMSE=%.4f, R2=%.4f) | Throttle MAE = %.4f | Brake MAE = %.4f",
        reg["steering_mae"],
        reg["steering_rmse"],
        reg["steering_r2"],
        reg["throttle_mae"],
        reg["brake_mae"],
    )
    logger.info(
        "Trọng số hợp nhất (Gated Fusion): CNN = %.3f | Context DNN = %.3f",
        gate["mean_cnn_gate_weight"],
        gate["mean_dnn_context_gate_weight"],
    )


if __name__ == "__main__":
    main()
