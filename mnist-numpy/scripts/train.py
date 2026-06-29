# scripts/train.py: CLI script for training a model on the full training set.

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SETTINGS, get_checkpoint, parse_args
from src.utils.helpers import set_seed
from src.utils import io
from src.core.factory import get_dataloader, get_wrapper
from src.core.trainer import Trainer


def main():
    args = parse_args()
    seed = SETTINGS["seed"]
    data_dir = SETTINGS["data_dir"]

    set_seed(seed)

    output_dir = None
    if args.save:
        if args.checkpoint is None:
            args.checkpoint = get_checkpoint(vars(args))
        output_dir = args.output_dir or os.path.dirname(args.checkpoint)
        os.makedirs(output_dir, exist_ok=True)

    wrapper = get_wrapper(args.task, args.model_type, device=args.device)
    if args.save and args.checkpoint and os.path.exists(args.checkpoint):
        io.load_model(wrapper.model, args.checkpoint)

    train_loader = get_dataloader("train", args.task, args.model_type,
                                  data_dir, batch_size=args.batch_size, seed=seed)
    valid_loader = get_dataloader("test", args.task, args.model_type,
                                  data_dir, batch_size=args.batch_size, seed=seed)

    trainer = Trainer(wrapper, output_dir=output_dir)
    history = trainer.fit(train_loader, valid_loader, max_epochs=args.max_epochs)

    if args.save:
        io.save_model(wrapper.model, args.checkpoint)
        trainer.save(history)


if __name__ == "__main__":
    main()
