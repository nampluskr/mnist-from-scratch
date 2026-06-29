# src/wrappers/binary_classifier.py: Training and evaluation wrapper for binary classification.

import numpy as np
from src.models.optimizers import Adam
from src.models.losses import binary_cross_entropy, binary_cross_entropy_grad
from src.models.metrics import binary_accuracy
from src.wrappers.base_wrapper import BaseWrapper


class BinaryClassifier(BaseWrapper):
    """Binary classification wrapper."""

    def __init__(self, model, optimizer=None, xp=np):
        super().__init__(model, optimizer, xp)
        self.optimizer = optimizer or Adam(model, lr=0.001)
        self.loss_fn = binary_cross_entropy
        self.loss_fn_grad = binary_cross_entropy_grad
        self.metrics = {"acc": binary_accuracy}

    def predict_step(self, x):
        out = super().predict_step(x)
        return (out > 0.5).astype(int).flatten()
