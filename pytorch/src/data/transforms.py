# src/data/transforms.py: Callable transform classes for pytorch tensors.

import torch
import torch.nn.functional as F


class Compose:
    """Apply a sequence of transforms to a sample."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x


class Rescale:
    """Scale tensor values by a constant factor."""

    def __init__(self, scale=1/255.0):
        self.scale = scale

    def __call__(self, x):
        return torch.as_tensor(x, dtype=torch.float32) * self.scale


class Flatten:
    """Flatten a sample tensor to 1D."""

    def __call__(self, x):
        return torch.as_tensor(x).flatten()


class Reshape:
    """Reshape a sample tensor to the given shape."""

    def __init__(self, shape):
        self.shape = shape

    def __call__(self, x):
        return torch.as_tensor(x).reshape(self.shape)


class OneHot:
    """Convert a scalar integer label to one-hot float32 of shape (num_classes,)."""

    def __init__(self, num_classes=10):
        self.num_classes = num_classes

    def __call__(self, x):
        return F.one_hot(torch.as_tensor(x, dtype=torch.int64), self.num_classes).float()


class Binarize:
    """Convert a scalar label to binary float32 (even=0, odd=1) of shape (1,)."""

    def __call__(self, x):
        return torch.as_tensor([x % 2], dtype=torch.float32)


class Regress:
    """Normalize a scalar label to float32 in [0, 1] of shape (1,)."""

    def __call__(self, x):
        return torch.as_tensor([x / 9.0], dtype=torch.float32)


class ToFloat:
    """Convert a sample to float32 tensor."""

    def __call__(self, x):
        return torch.as_tensor(x, dtype=torch.float32)


class ToLong:
    """Convert a sample to int64 tensor."""

    def __call__(self, x):
        return torch.as_tensor(x, dtype=torch.int64)


class Denormalize:
    """Reverse Normalize: restore original scale with x * std + mean."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return x * self.std + self.mean


class ToImage:
    """Convert model-input image to (H, W) numpy array for display."""

    def __init__(self, height=28, width=28):
        self.height = height
        self.width = width

    def __call__(self, x):
        import numpy as np
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        else:
            x = np.asarray(x)
        return x.reshape(self.height, self.width)
