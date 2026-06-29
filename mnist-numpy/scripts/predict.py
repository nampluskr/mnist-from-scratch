# scripts/predict.py: CLI script for running predictions on the test set.

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SETTINGS, get_checkpoint, parse_args
from src.utils import io
from src.core.factory import get_dataloader, get_wrapper
from src.core.predictor import Predictor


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
                            labeled=False, batch_size=args.batch_size)

    predictor = Predictor(wrapper, output_dir=output_dir)
    preds = predictor.predict(loader)
    print(preds)

    if args.save:
        predictor.save(preds)


if __name__ == "__main__":
    main()
