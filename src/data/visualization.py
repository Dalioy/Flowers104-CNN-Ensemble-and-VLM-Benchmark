from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def plot_class_distribution(counts, save_path, title="Class distribution"):
    labels = list(counts.keys()); values = [counts[k] for k in labels]
    fig, ax = plt.subplots(figsize=(16, 4)); ax.bar(labels, values)
    ax.set(title=title, xlabel="Numeric class ID", ylabel="Images")
    ax.tick_params(axis="x", labelrotation=90); fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True); fig.savefig(save_path, dpi=160); plt.show(); plt.close(fig)

def show_samples(records, class_names=None, n=12, save_path=None):
    import random
    chosen = random.sample(records, min(n, len(records)))
    cols = 4; rows = (len(chosen)+cols-1)//cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3*rows)); axes = np.array(axes).reshape(-1)
    for ax, rec in zip(axes, chosen):
        ax.imshow(Image.open(rec["path"]).convert("RGB"))
        label = int(rec["label"])
        name = class_names[label] if class_names else str(label)
        ax.set_title(f"{label}: {name}"); ax.axis("off")
    for ax in axes[len(chosen):]: ax.axis("off")
    fig.tight_layout()
    if save_path: Path(save_path).parent.mkdir(parents=True, exist_ok=True); fig.savefig(save_path, dpi=160)
    plt.show(); plt.close(fig)
