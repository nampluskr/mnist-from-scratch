# scripts/visualize.py: CLI script for visualizing model predictions on the test set.

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SETTINGS, get_checkpoint, parse_args
from src.utils import io
from src.core.factory import get_dataloader, get_wrapper
from src.core.visualizer import Visualizer


def main():
    args = parse_args()
    data_dir = SETTINGS["data_dir"]

    if args.checkpoint is None:
        args.checkpoint = get_checkpoint(vars(args))
    output_dir = args.output_dir or os.path.dirname(args.checkpoint)

    wrapper = get_wrapper(args.task, args.model_type, device=args.device)
    if args.checkpoint and os.path.exists(args.checkpoint):
        io.load_model(wrapper.model, args.checkpoint)

    loader = get_dataloader("test", args.task, args.model_type, data_dir,
                            labeled=True, batch_size=args.n_samples)

    visualizer = Visualizer(wrapper, output_dir=output_dir)
    if args.save:
        visualizer.save(loader)
    else:
        visualizer.show(loader)


if __name__ == "__main__":
    main()
