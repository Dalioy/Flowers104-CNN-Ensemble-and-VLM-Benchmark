from pathlib import Path
import random
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def most_confused_pairs(cm_counts, top_k=15, class_names=None):
    """Return top_k most confused (actual != predicted) pairs from a RAW INTEGER count matrix."""
    pairs = []
    n_rows, n_cols = cm_counts.shape
    for i in range(n_rows):
        for j in range(n_cols):
            if i != j and cm_counts[i, j] > 0:
                pairs.append((int(cm_counts[i, j]), i, j))
    pairs.sort(reverse=True)
    result = []
    for count, i, j in pairs[:top_k]:
        item = {"count": count, "actual": i, "predicted": j}
        if class_names is not None:
            item["actual_name"] = class_names[i] if 0 <= i < len(class_names) else str(i)
            item["predicted_name"] = class_names[j] if 0 <= j < len(class_names) else str(j)
        result.append(item)
    return result


def save_prediction_examples(records, y_true, y_pred, class_names, path, correct=True, limit=12, title=None):
    indices = [i for i, (a, b) in enumerate(zip(y_true, y_pred)) if (a == b) == correct]
    rng = random.Random(42)
    rng.shuffle(indices)
    indices = indices[:limit]
    if not indices:
        return
    cols = 4
    rows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.5 * rows))
    axes = list(np.array(axes).reshape(-1))
    for ax, i in zip(axes, indices):
        ax.imshow(Image.open(records[i]["path"]).convert("RGB"))
        t = int(y_true[i])
        p = int(y_pred[i])
        t_name = class_names[t] if 0 <= t < len(class_names) else str(t)
        p_name = class_names[p] if 0 <= p < len(class_names) else ("INVALID" if p < 0 else str(p))
        ax.set_title(f"True: {t} {t_name}\nPred: {p} {p_name}", fontsize=9)
        ax.axis("off")
    for ax in axes[len(indices) :]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.show()
    plt.close(fig)
