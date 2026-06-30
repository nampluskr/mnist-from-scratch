# scripts/visualize.py: CLI script for visualizing model predictions on the test set.

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import parse_args, get_experiment
from src.utils import io
from src.core.factory import get_samples, get_wrapper
from src.data.dataset import Dataset
from src.data.dataloader import Dataloader
from src.core.visualizer import Visualizer


def main():
    args = parse_args()
    exp_name = get_experiment(vars(args))
    output_dir = os.path.join(args.output_dir, args.task, exp_name)
    checkpoint = args.checkpoint or os.path.join(output_dir, "model.npz")

    wrapper = get_wrapper(args.task, args.model_type, device=args.device)
    if os.path.exists(checkpoint):
        io.load_model(wrapper.model, checkpoint)

    images, labels = get_samples("test", args.task, args.model_type, args.data_dir,
                          num_samples=args.num_samples, labeled=True)
    dataset = Dataset(images, labels)
    dataloader = Dataloader("test", dataset, batch_size=args.batch_size)

    visualizer = Visualizer(wrapper, output_dir=output_dir, ncols=8)
    if args.save:
        visualizer.save(dataloader)
    else:
        visualizer.show(dataloader)


if __name__ == "__main__":
    main()
