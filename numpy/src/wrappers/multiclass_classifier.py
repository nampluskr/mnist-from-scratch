# src/wrappers/multiclass_classifier.py: Training and evaluation wrapper for multiclass classification.

import numpy as np
from src.models.optimizers import Adam
from src.models.losses import cross_entropy, cross_entropy_grad
from src.models.metrics import accuracy
from src.wrappers.base_wrapper import BaseWrapper


class MulticlassClassifier(BaseWrapper):
    """Multiclass classification wrapper."""

    def __init__(self, model, optimizer=None, xp=np):
        super().__init__(model, optimizer, xp)
        self.optimizer = optimizer or Adam(model, lr=0.001)
        self.loss_fn = cross_entropy
        self.loss_fn_grad = cross_entropy_grad
        self.metrics = {"acc": accuracy}

    def predict_step(self, x):
        out = super().predict_step(x)
        return out.argmax(axis=1)
