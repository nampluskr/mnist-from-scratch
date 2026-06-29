# src/core/common.py: Common utility functions for core training and inference modules.

import numpy as np


def to_batch(x, y=None):
    """Ensure x (and optionally y) are 2-D numpy arrays."""
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[None]
    if y is None:
        return x
    y = np.asarray(y)
    if y.ndim == 1:
        y = y[None]
    return x, y


def format_result(result):
    """Format a result dict as a space-separated key=value string."""
    return " ".join(f"{k}={v:.3f}" for k, v in result.items())
