# src/data/transforms.py: Callable transform classes for numpy arrays.

import numpy as np


class Compose:
    """Apply a sequence of transforms in order."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x


class Rescale:
    """Scale array values by a constant factor."""

    def __init__(self, scale=1/255.0):
        self.scale = scale

    def __call__(self, x):
        return x.astype(np.float32) * self.scale


class Normalize:
    """Standardize array with given mean and std."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return (x.astype(np.float32) - self.mean) / self.std


class Flatten:
    """Flatten a sample array to 1D."""

    def __call__(self, x):
        return x.flatten()


class Reshape:
    """Reshape a sample array to the given shape."""

    def __init__(self, shape):
        self.shape = shape

    def __call__(self, x):
        return x.reshape(self.shape)


class OneHot:
    """Convert a scalar integer label to one-hot float32 of shape (num_classes,)."""

    def __init__(self, num_classes=10):
        self.num_classes = num_classes

    def __call__(self, x):
        out = np.zeros(self.num_classes, dtype=np.float32)
        out[x] = 1.0
        return out


class Binarize:
    """Convert a scalar label to binary float32 (even=0, odd=1) of shape (1,)."""

    def __call__(self, x):
        return np.array([x % 2], dtype=np.float32)


class Regress:
    """Normalize a scalar label to float32 in [0, 1] of shape (1,)."""

    def __call__(self, x):
        return np.array([x / 9.0], dtype=np.float32)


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
        x = x.get() if hasattr(x, "get") else np.asarray(x)
        return x.reshape(self.height, self.width)
