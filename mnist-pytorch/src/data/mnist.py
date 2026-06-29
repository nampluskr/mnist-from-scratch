# src/data/mnist.py: MNIST raw data loader from local gzip files.

import os
import gzip
import struct
import numpy as np

_SPLIT_FILES = {
    "train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
    "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
}


def load_images(split, data_dir):
    """Load MNIST images for the given split as a uint8 array of shape (N, 28, 28)."""
    if split not in _SPLIT_FILES:
        raise ValueError(f"Unknown split: {split}")

    filename, _ = _SPLIT_FILES[split]
    path = os.path.join(data_dir, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    with gzip.open(path, "rb") as f:
        _, n, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)

    return data.reshape(n, rows, cols).copy()


def load_labels(split, data_dir, onehot=False):
    """Load MNIST labels for the given split as a uint8 array of shape (N,) or (N, 10)."""
    if split not in _SPLIT_FILES:
        raise ValueError(f"Unknown split: {split}")

    _, filename = _SPLIT_FILES[split]
    path = os.path.join(data_dir, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    with gzip.open(path, "rb") as f:
        _, n = struct.unpack(">II", f.read(8))
        data = np.frombuffer(f.read(), dtype=np.uint8)

    if onehot:
        data = np.eye(10, dtype=np.uint8)[data]

    return data.copy()
