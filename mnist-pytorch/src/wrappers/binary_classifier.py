# src/wrappers/binary_classifier.py: Training and evaluation wrapper for binary classification.

import torch
import torch.nn as nn
import torch.optim as optim
from src.models.metrics import binary_accuracy
from src.wrappers.base_wrapper import BaseWrapper


class BinaryClassifier(BaseWrapper):
    """Binary classification wrapper."""

    def __init__(self, model, optimizer=None, device=None):
        super().__init__(model, optimizer, device)
        self.optimizer = self.optimizer or optim.Adam(self.model.parameters(), lr=0.001)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.metrics = {"acc": binary_accuracy}

    @torch.no_grad()
    def predict_step(self, x):
        self.model.eval()
        logits = self.model(x.to(self.device))
        return (logits.sigmoid() > 0.5).long().cpu().numpy().ravel()
