# src/core/common.py: Common utility functions for core training and inference modules.

import torch


def to_batch(x, y=None):
    """Ensure x (and optionally y) are 2-D tensors."""
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.float32)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if y is None:
        return x
    if not isinstance(y, torch.Tensor):
        y = torch.tensor(y, dtype=torch.float32)
    if y.dim() == 0:
        y = y.unsqueeze(0)
    return x, y


def format_result(result):
    """Format a result dict as a space-separated key=value string."""
    return " ".join(f"{k}={v:.3f}" for k, v in result.items())
