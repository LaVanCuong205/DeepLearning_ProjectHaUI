"""Evaluation metrics and publication-quality scientific visualizations."""

from .metrics import evaluate_model
from .visualizer import (
    plot_confusion_matrix,
    plot_continuous_control_evaluation,
    plot_image_processing_stages,
    plot_training_curves,
)

__all__ = [
    "evaluate_model",
    "plot_training_curves",
    "plot_confusion_matrix",
    "plot_continuous_control_evaluation",
    "plot_image_processing_stages",
]
