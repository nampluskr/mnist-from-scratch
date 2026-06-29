# scripts/evaluate.py: CLI script for evaluating a model on the test set.

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SETTINGS, get_checkpoint, parse_args
from src.utils import io
from src.core.factory import get_dataloader, get_wrapper
from src.core.evaluator import Evaluator


def main():
    args = parse_args()
    seed = SETTINGS["seed"]
    data_dir = SETTINGS["data_dir"]

    if args.checkpoint is None:
        args.checkpoint = get_checkpoint(vars(args))
    output_dir = args.output_dir or os.path.dirname(args.checkpoint)

    wrapper = get_wrapper(args.task, args.model_type, device=args.device)
    if args.checkpoint and os.path.exists(args.checkpoint):
        io.load_model(wrapper.model, args.checkpoint)

    test_loader = get_dataloader("test", args.task, args.model_type,
                                 data_dir, batch_size=args.batch_size, seed=seed)

    evaluator = Evaluator(wrapper, output_dir=output_dir)
    result = evaluator.evaluate(test_loader)
    print(" ".join(f"{k}={v:.4f}" for k, v in result.items()))

    if args.save:
        evaluator.save(result)


if __name__ == "__main__":
    main()
