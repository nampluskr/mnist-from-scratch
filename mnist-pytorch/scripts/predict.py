# scripts/predict.py: CLI script for running predictions on the test set.

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import parse_args, get_experiment
from src.utils import io
from src.core.factory import get_dataloader, get_wrapper
from src.core.predictor import Predictor


def main():
    args = parse_args()
    exp_name = get_experiment(vars(args))
    output_dir = os.path.join(args.output_dir, args.task, exp_name)
    checkpoint = args.checkpoint or os.path.join(output_dir, "model.pth")

    wrapper = get_wrapper(args.task, args.model_type, device=args.device)
    if os.path.exists(checkpoint):
        io.load_model(wrapper.model, checkpoint)

    loader = get_dataloader("test", args.task, args.model_type, args.data_dir,
                            labeled=False, batch_size=args.batch_size)

    predictor = Predictor(wrapper, output_dir=output_dir)
    preds = predictor.predict(loader)

    if args.save:
        predictor.save(preds)


if __name__ == "__main__":
    main()
