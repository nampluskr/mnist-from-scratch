# src/utils/io.py: File I/O utilities for model weights and evaluation results.

import os
import json
import numpy as np
import torch


def save_model(model, checkpoint):
    """Save model state dict to a .pth file."""
    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    torch.save(model.state_dict(), checkpoint)


def load_model(model, checkpoint):
    """Load model state dict from a .pth file."""
    model.load_state_dict(torch.load(checkpoint, weights_only=True))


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
