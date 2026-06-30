# src/core/visualizer.py: Grid display of images with predicted and true labels.

import os
import numpy as np
import matplotlib.pyplot as plt
from src.data.transforms import ToImage


class Visualizer:
    """Grid image display with optional predicted and true labels."""

    def __init__(self, wrapper, output_dir=None, ncols=5, inverse_transform=None):
        self.wrapper = wrapper
        self.output_dir = output_dir
        self.ncols = ncols
        self.inverse_transform = inverse_transform or ToImage()

    def _render(self, images, labels, preds):
        if labels is not None:
            labels = np.asarray(labels)
            if labels.ndim > 1:
                labels = labels.argmax(axis=1)

        n = len(images)
        nrows = (n + self.ncols - 1) // self.ncols
        fig, axes = plt.subplots(nrows, self.ncols, figsize=(self.ncols * 1.5, nrows * 2.0))
        axes = np.array(axes).flatten()

        for i in range(n):
            axes[i].imshow(self.inverse_transform(images[i]), cmap="gray")
            axes[i].axis("off")

            if preds is not None and labels is not None:
                color = "blue" if preds[i] == labels[i] else "red"
                title = f"pred: {preds[i]}\ntrue: {labels[i]}"
            elif preds is not None:
                title, color = f"pred: {preds[i]}", "black"
            elif labels is not None:
                title, color = f"true: {labels[i]}", "black"
            else:
                title, color = "", "black"
            axes[i].set_title(title, fontsize=10, color=color)

        for j in range(n, len(axes)):
            axes[j].axis("off")

        fig.tight_layout()
        return fig

    def show_step(self, images, labels=None):
        preds = self.wrapper.predict_step(images)
        fig = self._render(images, labels, preds)
        plt.show()
        plt.close(fig)

    def save_step(self, images, labels=None, output_dir=None, filename="pred.png"):
        out = output_dir or self.output_dir
        os.makedirs(out, exist_ok=True)
        preds = self.wrapper.predict_step(images)
        fig = self._render(images, labels, preds)
        fig.savefig(os.path.join(out, filename), bbox_inches="tight")
        plt.close(fig)

    def show(self, dataloader):
        for batch in dataloader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            y = batch[1] if isinstance(batch, (tuple, list)) and len(batch) > 1 else None
            self.show_step(x, y)

    def save(self, dataloader, output_dir=None):
        out = output_dir or self.output_dir
        for i, batch in enumerate(dataloader):
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            y = batch[1] if isinstance(batch, (tuple, list)) and len(batch) > 1 else None
            self.save_step(x, y, output_dir=out, filename=f"batch_{i + 1:04d}.png")
