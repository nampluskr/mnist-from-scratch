# src/data/dataloader.py: Mini-batch iterator over a dataset with shuffle support.

import numpy as np


class Dataloader:
    """Mini-batch iterator with split-based shuffle and drop_last."""

    def __init__(self, split, dataset, batch_size=32, seed=42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = (split == "train")
        self.drop_last = (split == "train")
        self.seed = seed

    def __len__(self):
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        rng = np.random.default_rng(self.seed)
        indices = rng.permutation(n) if self.shuffle else np.arange(n)

        if self.drop_last:
            indices = indices[:n - n % self.batch_size]

        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start:start + self.batch_size]
            batch = [self.dataset[i] for i in batch_idx]
            if isinstance(batch[0], tuple):
                images = np.stack([b[0] for b in batch])
                targets = np.stack([b[1] for b in batch])
                yield images, targets
            else:
                yield np.stack(batch)
