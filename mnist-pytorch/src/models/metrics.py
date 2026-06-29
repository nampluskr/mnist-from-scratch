# src/models/metrics.py: Metric functions for classification and regression tasks.

import torch


def accuracy(logits, targets):
    """Multiclass accuracy for int64 targets."""
    return (logits.argmax(dim=1) == targets).float().mean()


def binary_accuracy(logits, targets):
    """Binary accuracy; sigmoid(x) >= 0.5 is equivalent to x > 0."""
    return ((logits > 0) == targets.bool()).float().mean()


def r2_score(preds, targets):
    """Coefficient of determination (R^2)."""
    ss_res = ((preds - targets) ** 2).sum()
    ss_tot = ((targets - targets.mean()) ** 2).sum()
    return 1.0 - ss_res / (ss_tot + 1e-8)
