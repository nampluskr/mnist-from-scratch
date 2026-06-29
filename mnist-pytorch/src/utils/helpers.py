# src/utils/helpers.py: Utility functions for seeding and visualization.

import random
import numpy as np
import torch
import matplotlib.pyplot as plt


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def plot_history(history):
    """Plot training (and optional validation) history curves."""
    train = history.get("train", {})
    valid = history.get("valid", {})
    keys = list(train.keys())

    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4))
    if len(keys) == 1:
        axes = [axes]

    for ax, key in zip(axes, keys):
        ax.plot(train[key], lw=2, label="train")
        if key in valid:
            ax.plot(valid[key], lw=2, label="valid")
        ax.set_title(key)
        ax.set_xlabel("epoch")
        ax.legend()

    fig.tight_layout()
    plt.show()


def decode_preds(preds, task):
    """Decode raw model outputs to display labels."""
    preds = np.asarray(preds)
    if task == "multiclass":
        return preds.argmax(axis=1)
    elif task == "binary":
        return (preds > 0.5).astype(int).flatten()
    return preds.flatten()
