# src/utils/io.py: File I/O utilities for model weights and evaluation results.

import os
import json
import numpy as np


def save_model(model, checkpoint):
    """Save model parameters to a .npz file."""
    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    params = {f"param_{i}": p.get() if hasattr(p, "get") else np.asarray(p)
              for i, p in enumerate(model.params)}
    np.savez(checkpoint, **params)


def load_model(model, checkpoint):
    """Load model parameters from a .npz file."""
    data = np.load(checkpoint)
    for p, key in zip(model.params, sorted(data.files)):
        if hasattr(p, "get"):
            import cupy as cp
            p[...] = cp.asarray(data[key])
        else:
            p[...] = data[key]


def save_json(data, save_dir, filename):
    """Save a dict to a JSON file."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(load_dir, filename):
    """Load a dict from a JSON file."""
    path = os.path.join(load_dir, filename)
    with open(path) as f:
        return json.load(f)


def save_csv(data, save_dir, filename):
    """Save an array to a CSV file."""
    os.makedirs(save_dir, exist_ok=True)
    np.savetxt(os.path.join(save_dir, filename), data, delimiter=",", fmt="%s")


def load_csv(load_dir, filename):
    """Load an array from a CSV file."""
    return np.loadtxt(os.path.join(load_dir, filename), delimiter=",")
