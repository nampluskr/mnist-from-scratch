# src/wrappers/regressor.py: Training and evaluation wrapper for regression tasks.

import torch
import torch.nn as nn
import torch.optim as optim
from src.models.metrics import r2_score
from src.wrappers.base_wrapper import BaseWrapper


class Regressor(BaseWrapper):
    """Regression wrapper."""

    def __init__(self, model, optimizer=None, device=None):
        super().__init__(model, optimizer, device)
        self.optimizer = self.optimizer or optim.Adam(self.model.parameters(), lr=0.001)
        self.loss_fn = nn.MSELoss()
        self.metrics = {"r2": r2_score}

    @torch.no_grad()
    def predict_step(self, x):
        self.model.eval()
        logits = self.model(x.to(self.device))
        return logits.cpu().numpy().ravel()
