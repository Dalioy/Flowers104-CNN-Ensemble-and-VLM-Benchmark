from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def save_confusion_matrix(y_true, y_pred, class_names, path, title="Confusion matrix (normalized)"):
    """Compute raw integer count confusion matrix and normalized matrix.
    Plots and saves the normalized matrix, and returns (cm_counts, cm_norm)."""
    labels = list(range(len(class_names)))
    cm_counts = confusion_matrix(y_true, y_pred, labels=labels, normalize=None)
    cm_norm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    fig, ax = plt.subplots(figsize=(18, 16))
    ConfusionMatrixDisplay(cm_norm, display_labels=labels).plot(
        ax=ax, xticks_rotation="vertical", include_values=False, colorbar=True
    )
    ax.set_title(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.show()
    plt.close(fig)
    return cm_counts, cm_norm
