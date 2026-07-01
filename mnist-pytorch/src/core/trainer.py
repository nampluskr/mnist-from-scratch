# src/core/trainer.py: Epoch-level training and evaluation loop for model wrappers.

import numpy as np
from src.utils.io import save_json


def format_result(result):
    """Format a result dict as a space-separated key=value string."""
    return " ".join(f"{k}={v:.3f}" for k, v in result.items())


class Trainer:
    """Epoch-level training and evaluation loop."""

    def __init__(self, wrapper, output_dir=None):
        self.wrapper = wrapper
        self.output_dir = output_dir

    def train(self, dataloader):
        result = {}
        for x, y in dataloader:
            batch = self.wrapper.train_step(x, y)
            for k, v in batch.items():
                result.setdefault(k, []).append(v)
        return {k: float(np.mean(v)) for k, v in result.items()}

    def evaluate(self, dataloader):
        result = {}
        for x, y in dataloader:
            batch = self.wrapper.eval_step(x, y)
            for k, v in batch.items():
                result.setdefault(k, []).append(v)
        return {k: float(np.mean(v)) for k, v in result.items()}

    def fit(self, train_loader, valid_loader=None, max_epochs=10):
        history = {"train": {}}
        if valid_loader is not None:
            history["valid"] = {}

        for epoch in range(1, max_epochs + 1):
            train_result = self.train(train_loader)
            for k, v in train_result.items():
                history["train"].setdefault(k, []).append(v)

            log = f"[{epoch:>2d}/{max_epochs}] {format_result(train_result)}"

            if valid_loader is not None:
                valid_result = self.evaluate(valid_loader)
                for k, v in valid_result.items():
                    history["valid"].setdefault(k, []).append(v)
                log += f" | {format_result(valid_result)}"

            print(log)
        return history

    def save(self, history, output_dir=None):
        save_json(history, output_dir or self.output_dir, "history.json")
