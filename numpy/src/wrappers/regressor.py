# src/wrappers/regressor.py: Training and evaluation wrapper for regression tasks.

import numpy as np
from src.models.optimizers import Adam
from src.models.losses import mse, mse_grad
from src.models.metrics import r2_score
from src.wrappers.base_wrapper import BaseWrapper


class Regressor(BaseWrapper):
    """Regression wrapper."""

    def __init__(self, model, optimizer=None, xp=np):
        super().__init__(model, optimizer, xp)
        self.optimizer = optimizer or Adam(model, lr=0.001)
        self.loss_fn = mse
        self.loss_fn_grad = mse_grad
        self.metrics = {"r2": r2_score}

    def predict_step(self, x):
        out = super().predict_step(x)
        return out.flatten()
