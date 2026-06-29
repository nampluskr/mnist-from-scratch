# scripts/config.py: shared settings, path helpers, and argument parser.

import os
import argparse

SETTINGS = {
    "data_dir": "/mnt/d/datasets/mnist",
    "seed": 42,
}


def get_experiment(cfg):
    """Return experiment name derived from task/model_type/batch_size/max_epochs."""
    return f"{cfg['task']}_{cfg['model_type']}_bs{cfg['batch_size']}_ep{cfg['max_epochs']}"


def get_checkpoint(cfg):
    """Return default checkpoint path derived from config dict."""
    exp_name = get_experiment(cfg)
    return os.path.join("outputs", cfg["task"], exp_name, "model.pth")


def parse_args():
    """Return parsed arguments for all scripts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="multiclass")
    parser.add_argument("--model_type", default="mlp")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_epochs", type=int, default=10)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--n_samples", type=int, default=16)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output_dir", default=None)
    return parser.parse_args()
