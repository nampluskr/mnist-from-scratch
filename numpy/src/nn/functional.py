# src/nn/functional.py: Activation functions and loss functions with gradients.

import numpy as np


def sigmoid(x):
    """Numerically stable sigmoid."""
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    out[~pos] = np.exp(x[~pos]) / (1.0 + np.exp(x[~pos]))
    return out


def softmax(x):
    """Softmax along the last axis."""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def relu(x):
    """ReLU activation."""
    return np.maximum(0.0, x)


def identity(x):
    """Identity (no-op) activation."""
    return x
