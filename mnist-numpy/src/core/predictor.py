# src/core/predictor.py: Inference loop over a dataloader.

import numpy as np
from src.utils.io import save_csv


class Predictor:
    """Dataloader-level inference wrapper."""

    def __init__(self, wrapper, output_dir=None):
        self.wrapper = wrapper
        self.output_dir = output_dir

    def predict(self, dataloader):
        all_preds = []
        for batch in dataloader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            all_preds.append(self.wrapper.predict_step(x))
        return np.concatenate(all_preds, axis=0)

    def save(self, preds, output_dir=None):
        save_csv(preds, output_dir or self.output_dir, "preds.csv")
