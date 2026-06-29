# src/core/evaluator.py: Evaluation loop over a dataloader.

import numpy as np
from src.utils.io import save_json


class Evaluator:
    """Dataloader-level evaluation wrapper."""

    def __init__(self, wrapper, output_dir=None):
        self.wrapper = wrapper
        self.output_dir = output_dir

    def evaluate(self, dataloader):
        result = {}
        for x, y in dataloader:
            batch = self.wrapper.eval_step(x, y)
            for k, v in batch.items():
                result.setdefault(k, []).append(v)
        return {k: float(np.mean(v)) for k, v in result.items()}

    def save(self, result, output_dir=None):
        save_json(result, output_dir or self.output_dir, "result.json")
