# scripts/config.py: shared settings, path helpers, and argument parser.

import os
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = {
    "data_dir": "/mnt/d/datasets/mnist",
    "output_dir": os.path.join(PROJECT_ROOT, "outputs"),
    "seed": 42,
    "num_samples": 128,

    "task": "multiclass",
    "model_type": "mlp",
    "batch_size": 32,
    "max_epochs": 10,
}


def get_experiment(cfg):
    """Return experiment name derived from task/model_type/batch_size/max_epochs."""
    return f"{cfg['task']}_{cfg['model_type']}_bs{cfg['batch_size']}_ep{cfg['max_epochs']}"


def parse_args():
    """Return parsed arguments for all scripts."""
    parser = argparse.ArgumentParser()
    parser.set_defaults(**DEFAULTS)
    parser.add_argument("--task")
    parser.add_argument("--model_type")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--max_epochs", type=int)

    parser.add_argument("--save", action="store_true")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--num_samples", type=int)
    parser.add_argument("--output_dir")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device")
    return parser.parse_args()
