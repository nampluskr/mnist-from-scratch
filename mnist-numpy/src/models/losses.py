# src/models/losses.py: Loss functions and their gradients for classification and regression.

import numpy as np
from src.nn.functional import sigmoid, softmax


def cross_entropy(logits, targets):
    """Softmax cross-entropy loss for one-hot targets."""
    preds = softmax(logits)
    return -np.mean(np.sum(targets * np.log(preds + 1e-8), axis=1))


def cross_entropy_grad(logits, targets):
    """Gradient of softmax cross-entropy w.r.t. logits."""
    return (softmax(logits) - targets) / len(logits)


def binary_cross_entropy(logits, targets):
    """Numerically stable sigmoid binary cross-entropy loss."""
    return np.mean(
        np.maximum(logits, 0) - logits * targets + np.log(1 + np.exp(-np.abs(logits)))
    )


def binary_cross_entropy_grad(logits, targets):
    """Gradient of sigmoid binary cross-entropy w.r.t. logits."""
    return (sigmoid(logits) - targets) / len(logits)


def mse(preds, targets):
    """Mean squared error loss."""
    return np.mean((preds - targets) ** 2)


def mse_grad(preds, targets):
    """Gradient of MSE w.r.t. preds."""
    return 2.0 * (preds - targets) / len(preds)
