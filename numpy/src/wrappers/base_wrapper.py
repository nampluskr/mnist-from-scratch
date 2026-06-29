# src/wrappers/base_wrapper.py: Abstract base class for task-specific training wrappers.

import numpy as np


class BaseWrapper:
    """Task-agnostic training and evaluation wrapper."""

    def __init__(self, model, optimizer=None, xp=np):
        self.model = model
        self.optimizer = optimizer
        self.xp = xp
        self.loss_fn = None
        self.loss_fn_grad = None
        self.metrics = {}

    def train_step(self, x, y):
        x = self.xp.asarray(x)
        y = self.xp.asarray(y)
        self.model.train()

        logits = self.model(x)
        loss = self.loss_fn(logits, y)
        result = {"loss": float(loss)}
        for name, metric_fn in self.metrics.items():
            result[name] = float(metric_fn(logits, y))

        dout = self.loss_fn_grad(logits, y)
        self.model.backward(dout)
        self.optimizer.step()
        return result

    def eval_step(self, x, y):
        x = self.xp.asarray(x)
        y = self.xp.asarray(y)
        self.model.eval()

        logits = self.model(x)
        loss = self.loss_fn(logits, y)
        result = {"loss": float(loss)}
        for name, metric_fn in self.metrics.items():
            result[name] = float(metric_fn(logits, y))
        return result

    def predict_step(self, x):
        x = self.xp.asarray(x)
        self.model.eval()
        out = self.model(x)
        return out.get() if hasattr(out, "get") else np.asarray(out)
