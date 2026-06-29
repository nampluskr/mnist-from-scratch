# src/wrappers/multiclass_classifier.py: Training and evaluation wrapper for multiclass classification.

import torch
import torch.nn as nn
import torch.optim as optim
from src.models.metrics import accuracy
from src.wrappers.base_wrapper import BaseWrapper


class MulticlassClassifier(BaseWrapper):
    """Multiclass classification wrapper."""

    def __init__(self, model, optimizer=None, device=None):
        super().__init__(model, optimizer, device)
        self.optimizer = self.optimizer or optim.Adam(model.parameters(), lr=0.001)
        self.loss_fn = nn.CrossEntropyLoss()
        self.metrics = {"acc": accuracy}

    @torch.no_grad()
    def predict_step(self, x):
        self.model.eval()
        logits = self.model(x.to(self.device))
        return logits.argmax(dim=1).cpu().numpy()
