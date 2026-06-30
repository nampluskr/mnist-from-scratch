# experiments/run.py: Batch runner for train / evaluate / predict / visualize via subprocess.

import argparse
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.config import get_experiment

MODES = ["train", "evaluate", "predict", "visualize"]


def run(mode, configs):
    """Run scripts/{mode}.py for each config via subprocess."""
    script = f"scripts/{mode}.py"
    total = len(configs)
    results = []

    for i, cfg in enumerate(configs, 1):
        exp_name = get_experiment(cfg)
        print(f"\n[{i}/{total}] {mode} | {exp_name}")
        try:
            subprocess.run(
                [sys.executable, script,
                 "--task", cfg["task"],
                 "--model_type", cfg["model_type"],
                 "--batch_size", str(cfg["batch_size"]),
                 "--max_epochs", str(cfg["max_epochs"]),
                 "--save",
                 *( ["--device", cfg["device"]] if "device" in cfg else [] )],
                check=True,
            )
            results.append({"exp_name": exp_name, "success": True, "error": None})
            print(f"[OK] {exp_name}")
        except subprocess.CalledProcessError as e:
            results.append({"exp_name": exp_name, "success": False, "error": str(e)})
            print(f"[FAIL] {exp_name}: {e}")

    success = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    print(f"\n[done] {len(success)}/{total} success, {len(failed)} failed")
    for r in failed:
        print(f"  [FAIL] {r['exp_name']}: {r['error']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES + ["all"], default="all")
    args = parser.parse_args()

    CONFIGS = [
        {"task": "multiclass", "model_type": "mlp", "max_epochs": 10, "batch_size": 32, "device": "cpu"},
        {"task": "multiclass", "model_type": "cnn", "max_epochs": 10, "batch_size": 32, "device": "gpu"},
        {"task": "binary",     "model_type": "mlp", "max_epochs": 10, "batch_size": 32, "device": "cpu"},
        {"task": "binary",     "model_type": "cnn", "max_epochs": 10, "batch_size": 32, "device": "gpu"},
        {"task": "regression", "model_type": "mlp", "max_epochs": 10, "batch_size": 32, "device": "cpu"},
        {"task": "regression", "model_type": "cnn", "max_epochs": 10, "batch_size": 32, "device": "gpu"},
    ]

    modes = MODES if args.mode == "all" else [args.mode]
    for mode in modes:
        run(mode, CONFIGS)
