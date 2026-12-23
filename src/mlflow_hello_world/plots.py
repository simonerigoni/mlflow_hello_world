# Evaluation plots logged as MLflow artifacts
#
# python -m mlflow_hello_world.plots
"""Pure matplotlib helpers that save confusion matrix and ROC curve PNGs."""

from pathlib import Path

import matplotlib
import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve

# Use the non-interactive backend so headless Linux CI and Windows terminals never fail.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mlflow_hello_world import config  # noqa: E402


def save_confusion_matrix(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    output_path: Path,
) -> Path:
    """Render and save a confusion matrix PNG for binary churn predictions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Retained (0)", "Churned (1)"],
    )
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Test Set Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def save_roc_curve(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    roc_auc: float,
    output_path: Path,
) -> Path:
    """Render and save a ROC curve PNG with the AUC in the legend."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, linewidth=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Test Set ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    sample_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    sample_pred = np.array([0, 1, 1, 1, 0, 0, 0, 1])
    sample_prob = np.array([0.15, 0.55, 0.85, 0.90, 0.20, 0.40, 0.10, 0.80])

    cm_path = save_confusion_matrix(
        sample_true, sample_pred, config.TEMP_FOLDER / "sample_confusion_matrix.png"
    )
    roc_path = save_roc_curve(
        sample_true, sample_prob, 0.88, config.TEMP_FOLDER / "sample_roc_curve.png"
    )
    print(f"Saved sample plots to {cm_path} and {roc_path}")
