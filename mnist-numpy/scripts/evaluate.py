# scripts/evaluate.py: CLI script for evaluating a model on the test set.

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import parse_args, get_experiment
from src.utils import io
from src.core.factory import get_dataloader, get_wrapper
from src.core.trainer import format_result
from src.core.evaluator import Evaluator


def main():
    args = parse_args()
    exp_name = get_experiment(vars(args))
    output_dir = os.path.join(args.output_dir, args.task, exp_name)
    checkpoint = args.checkpoint or os.path.join(output_dir, "model.npz")

    wrapper = get_wrapper(args.task, args.model_type, device=args.device)
    if os.path.exists(checkpoint):
        io.load_model(wrapper.model, checkpoint)

    test_loader = get_dataloader("test", args.task, args.model_type,
                                 args.data_dir, batch_size=args.batch_size)

    evaluator = Evaluator(wrapper, output_dir=output_dir)
    result = evaluator.evaluate(test_loader)
    print(" ".join(f"{k}={v:.4f}" for k, v in result.items()))

    if args.save:
        evaluator.save(result)
    else:
        print(f"Evaluation: {format_result(result)}")


if __name__ == "__main__":
    main()
