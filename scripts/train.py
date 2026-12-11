"""Standalone training script for Hybrid CNN + DNN Autonomous Car Controller."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import create_dataloaders
from src.evaluation.visualizer import plot_training_curves
from src.models.hybrid_cnn_dnn import HybridCNNDNNController
from src.training.trainer import HybridTrainer
from src.utils import load_config, resolve_path, set_seed, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện mạng lai CNN kết hợp DNN điều khiển ô tô tự hành."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch huấn luyện")
    parser.add_argument("--resume", type=str, default=None, help="Tiếp tục huấn luyện từ checkpoint .pt")
    parser.add_argument("--lr", type=float, default=None, help="Ghi đè learning rate")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config["project"]["seed"]))

    log_dir = resolve_path(config["paths"]["log_dir"])
    setup_logger(log_file=log_dir / "train.log")

    processed_dir = resolve_path(config["paths"]["processed_data_dir"])
    checkpoint_dir = resolve_path(config["paths"]["checkpoint_dir"])
    figure_dir = resolve_path(config["paths"]["figure_dir"])

    train_loader, valid_loader, _, class_weights = create_dataloaders(config, processed_dir)
    model = HybridCNNDNNController(config)

    trainer = HybridTrainer(
        model=model,
        config=config,
        class_weights=class_weights,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
    )
    resume_path = Path(args.resume) if args.resume else None
    prior_history = None
    history_csv = log_dir / "training_history.csv"
    if resume_path is not None and history_csv.exists():
        import pandas as pd

        prior_history = pd.read_csv(history_csv).to_dict(orient="records")

    result = trainer.fit(
        train_loader,
        valid_loader,
        epochs_override=args.epochs,
        resume_checkpoint=resume_path,
        lr_override=args.lr,
        prior_history=prior_history,
    )
    plot_training_curves(Path(result["history_csv"]), figure_dir / "training_curves.png")


if __name__ == "__main__":
    main()
