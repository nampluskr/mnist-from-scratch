# src/wrappers/base_wrapper.py: Abstract base class for task-specific training wrappers.

import torch


class BaseWrapper:
    """Task-agnostic training and evaluation wrapper."""

    def __init__(self, model, optimizer=None, device=None):
        if device in ("gpu", "cuda"):
            self.device = torch.device("cuda")
        elif device == "cpu":
            self.device = torch.device("cpu")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.loss_fn = None
        self.metrics = {}

    def train_step(self, x, y):
        self.model.train()
        x, y = x.to(self.device), y.to(self.device)

        self.optimizer.zero_grad()
        logits = self.model(x)
        loss = self.loss_fn(logits, y)
        loss.backward()
        self.optimizer.step()

        result = {"loss": loss.item()}
        with torch.no_grad():
            for name, metric_fn in self.metrics.items():
                result[name] = metric_fn(logits, y).item()
        return result

    @torch.no_grad()
    def eval_step(self, x, y):
        self.model.eval()
        x, y = x.to(self.device), y.to(self.device)

        logits = self.model(x)
        loss = self.loss_fn(logits, y)
        result = {"loss": loss.item()}
        for name, metric_fn in self.metrics.items():
            result[name] = metric_fn(logits, y).item()
        return result

    @torch.no_grad()
    def predict_step(self, x):
        self.model.eval()
        logits = self.model(x.to(self.device))
        return logits.cpu().numpy()
